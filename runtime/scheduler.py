"""执行计划调度器：计划序提交 + 逐命令形状绑定（动态模式）。"""

from __future__ import annotations

import threading
import weakref

from contracts.exec_plan import ExecutionPlan
from runtime.shape_bind import bind_command_shapes

# waits 引用校验按计划身份只做一次。条目以弱引用持有计划：计划被回收后
# 自动清除，之后同地址的新计划不会被误判为「已校验」而跳过防线。
_VALIDATED: "weakref.WeakValueDictionary[int, ExecutionPlan]" = (
    weakref.WeakValueDictionary())


def _validate_plan(plan: ExecutionPlan) -> None:
    ids = {cmd.id for cmd in plan.commands}
    unknown = {dep for cmd in plan.commands for dep in cmd.waits
               if dep not in ids}
    if unknown:
        raise ValueError(f"计划依赖了不存在的命令：{sorted(unknown)}")
    _VALIDATED[id(plan)] = plan


class EventScheduler:
    """按计划序把命令交给 HAL，完成等待直接落在命令 future 上。

    D1 的就绪驱动提交经剖析证伪（保序约束下相对全量提交无收益），调度器
    保留的价值是逐命令形状绑定与统一的动态入口。
    """

    def __init__(self, plan: ExecutionPlan, hal, ctx=None) -> None:
        self.plan = plan
        self.hal = hal
        self.ctx = ctx
        self.events = hal.events_table(ctx)
        self.error: BaseException | None = None
        self._events: list = []  # 本次 run 提交的 event，wait() 逐个直等
        self._thread: threading.Thread | None = None
        _validate_plan(plan)

    def run(self) -> dict[int, object]:
        """启动提交线程并等全部命令完成。"""
        self._thread = threading.Thread(
            target=self._loop, name="event-scheduler", daemon=True)
        self._thread.start()
        self.wait()
        return self.events

    def wait(self) -> dict[int, object]:
        """等待本次 run 的全部命令完成；提交或执行异常在这里抛出。

        旧的「逐命令回调 + 条件变量 notify」让每条命令完成都唤醒主线程一次
        （万级命令 = 万级线程切换，4L decode 每步多耗 ~1s），改为 join 提交
        线程后逐 future 等待，与静态路径同构。
        """
        if self._thread is not None:
            self._thread.join()
        if self.error is not None:
            raise self.error
        for event in self._events:
            event.future.result()
        return self.events

    def _loop(self) -> None:
        try:
            env = self._shape_env()
            for cmd in self.plan.commands:
                if env:
                    cmd = bind_command_shapes(cmd, env)
                event = self.hal.submit(cmd, self.ctx)
                self.events[cmd.id] = event
                self._events.append(event)
        except BaseException as exc:
            self.error = exc

    def _shape_env(self) -> dict[str, int]:
        """本次执行的符号维取值；包络执行时不绑定。

        提交线程没有安装 ExecutionContext（只有 worker 线程装），ctx 路径
        要直接读调度器自己持有的 ctx，不能走 hal 的线程局部回退。
        """
        if self.ctx is None:
            env = getattr(self.hal, "bound_shape_env", None)
            if env is not None:
                return dict(env)
            tokens = self.hal.bound_shape_tokens
            return {"T": int(tokens)} if tokens else {}
        if self.ctx.envelope_shapes:
            return {}
        env = {}
        if self.ctx.num_tokens is not None:
            env["T"] = int(self.ctx.num_tokens)
        if self.ctx.batch_size is not None:
            env["B"] = int(self.ctx.batch_size)
        return env
