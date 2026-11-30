"""
无需 API Key 的演示: 用脚本化的假模型跑 6 个场景。

    python demo.py

假模型 FakeChatModel 的接口与真实 ChatModel 对齐 (invoke / bind_tools / with_structured_output),
换成真实模型时只需替换 main() 里的 llm, 图的代码一行不用改。

目标文本里用一个小 DSL 描述计划, 方便观察调度:
    A: 任务文本              -> 无依赖, 可立即并行
    B: 任务文本 <- A         -> 依赖 A, 必须等 A 完成 (串行)
任务文本里的标记控制 worker 的行为:
    [use-tool]      正常调一次工具再回答
    [loop-forever]  永远请求调工具 (用来触发 worker 的 max_iterations)
    [crash]         模型直接抛异常 (用来触发 failed -> 重规划)
"""

from __future__ import annotations

import re
import time
import uuid

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool

from .plan_agent import Plan, PlanStep, build_plan_agent, make_worker, run

# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #


@tool
def slow_echo(text: str) -> str:
    """回显文本 (模拟一次耗时 0.3 秒的 IO 操作)。"""
    time.sleep(0.3)
    return f"echo: {text}"


# --------------------------------------------------------------------------- #
# 脚本化的假模型
# --------------------------------------------------------------------------- #

_MARKERS = ("[loop-forever]", "[use-tool]", "[crash]", "[no-tools]")


class FakeChatModel:
    """按任务文本里的标记决定行为; 规划器部分会把上一轮计划记在 memory 里以便重规划。"""

    def __init__(self) -> None:
        self.tools: list = []
        self.schema: type | None = None
        self.memory: dict = {}

    def _clone(self) -> "FakeChatModel":
        clone = FakeChatModel()
        clone.tools, clone.schema, clone.memory = self.tools, self.schema, self.memory
        return clone

    def bind_tools(self, tools: list) -> "FakeChatModel":
        clone = self._clone()
        clone.tools = tools
        return clone

    def with_structured_output(self, schema: type) -> "FakeChatModel":
        clone = self._clone()
        clone.schema = schema
        return clone

    def invoke(self, messages: list):
        question = [m for m in messages if isinstance(m, HumanMessage)][-1].content
        if self.schema is not None:
            return self._plan(question)
        return self._act(messages)

    # -- planner ----------------------------------------------------------- #
    def _plan(self, question: str) -> Plan:
        block = re.search(r"\[plan\](.*?)\[/plan\]", question, re.S)
        steps: list[PlanStep] = []
        if block:
            for line in block.group(1).strip().splitlines():
                head, _, deps = line.partition("<-")
                sid, _, task = head.partition(":")
                steps.append(
                    PlanStep(
                        id=sid.strip(),
                        task=task.strip(),
                        depends_on=[d.strip() for d in deps.split(",") if d.strip()],
                    )
                )
        self.memory["last_plan"] = steps

        if "上一轮执行结果" not in question:
            return Plan(steps=steps)

        # 重规划: done 的保留原 id, 失败的换新 id 并去掉会出问题的标记, 未执行的保留并改指向新的依赖
        failed = set(re.findall(r"- (\S+) \[(?:failed|max_iterations)\]", question))
        remap: dict[str, str] = {}
        new_steps: list[PlanStep] = []
        for step in steps:
            if step.id in failed:
                clean = re.sub(r"\[(loop-forever|crash)\]", "[no-tools]", step.task)
                new_id = f"{step.id}-fix"
                remap[step.id] = new_id
                new_steps.append(
                    PlanStep(
                        id=new_id, task=f"重做: {clean}", depends_on=step.depends_on
                    )
                )
            else:
                new_steps.append(
                    PlanStep(
                        id=step.id,
                        task=step.task,
                        depends_on=[remap.get(d, d) for d in step.depends_on],
                    )
                )
        self.memory["last_plan"] = new_steps
        return Plan(thought="针对失败步骤修正", steps=new_steps)

    # -- worker ------------------------------------------------------------ #
    def _act(self, messages: list) -> AIMessage:
        task = [m for m in messages if isinstance(m, HumanMessage)][-1].content
        if "[crash]" in task:
            raise RuntimeError("模拟模型调用崩溃")
        tool_results = [m for m in messages if isinstance(m, ToolMessage)]
        wants_tool = "[loop-forever]" in task or (
            "[use-tool]" in task and not tool_results
        )
        if wants_tool:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "slow_echo",
                        "args": {"text": f"第 {len(tool_results) + 1} 次调用"},
                        "id": f"call_{uuid.uuid4().hex[:8]}",
                        "type": "tool_call",
                    }
                ],
            )
        note = f" (参考工具输出: {tool_results[-1].content})" if tool_results else ""
        task_line = task.split("\n", 1)[
            0
        ]  # 只取 "[步骤 X] 任务" 这一行, 不带上游上下文
        return AIMessage(content=f"完成: {task_line.split('] ', 1)[-1][:40]}{note}")


# --------------------------------------------------------------------------- #
# 场景
# --------------------------------------------------------------------------- #

SCENARIOS = [
    (
        "场景 1: 纯串行 A -> B -> C",
        "[plan]\nA: 抓取数据 [use-tool]\nB: 清洗数据 <- A\nC: 生成报告 <- B\n[/plan]",
        {},
    ),
    (
        "场景 2: 纯并行 A ∥ B ∥ C",
        "[plan]\nA: 抓取数据 [use-tool]\nB: 清洗数据 [use-tool]\nC: 生成图表 [use-tool]\n[/plan]",
        {},
    ),
    (
        "场景 3: 混合 A -> (B ∥ C) -> D",
        "[plan]\nA: 抓取数据\nB: 清洗数据 <- A\nC: 生成图表 <- A\nD: 汇总报告 <- B, C\n[/plan]",
        {},
    ),
    (
        "场景 4: worker 预算耗尽 -> 重规划恢复",
        "[plan]\nA: 一直调工具 [loop-forever]\nB: 汇总 <- A\n[/plan]",
        {"max_worker_iterations": 3, "max_plan_iterations": 3},
    ),
    (
        "场景 5: 外层预算耗尽 (max_plan_iterations=1, 不给重规划机会)",
        "[plan]\nA: 一直调工具 [loop-forever]\nB: 汇总 <- A\n[/plan]",
        {"max_worker_iterations": 2, "max_plan_iterations": 1},
    ),
    (
        "场景 6: worker 崩溃 -> 标记 failed -> 重规划 (同波其它步骤不受影响)",
        "[plan]\nA: 会崩溃的步骤 [crash]\nB: 独立步骤\nC: 依赖 A 的步骤 <- A, B\n[/plan]",
        {},
    ),
]


def main() -> None:
    llm = FakeChatModel()
    workers = {"generic": make_worker(llm, [slow_echo])}
    agent = build_plan_agent(llm, workers)

    for title, goal, kwargs in SCENARIOS:
        llm.memory.clear()
        started = time.perf_counter()
        out = run(agent, goal, **kwargs)
        elapsed = time.perf_counter() - started

        print("=" * 72)
        print(title)
        print("-" * 72)
        for line in out["progress_log"]:
            print(f"  {line}")
        print(f"  规划轮数: {out['plan_iteration']}   耗时: {elapsed:.2f}s")
        print(f"  stop_reason: {out['stop_reason']}")
        print("  最终报告:")
        for part in out["final_report"].split("\n\n"):
            print("    " + part.replace("\n", "\n    "))


if __name__ == "__main__":
    main()
