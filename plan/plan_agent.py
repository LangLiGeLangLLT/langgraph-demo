"""
基于 LangGraph 的「规划 + 串/并行执行 + Agent Loop」参考实现
================================================================

对应文档: https://docs.langchain.com/oss/python/langgraph/workflows-agents
  - Orchestrator-worker / Creating workers in LangGraph  -> Send API 动态创建 worker
  - Agents                                              -> llm_call <-> tool_node 循环
  - 所有 worker 并行写入同一个 state key                  -> Annotated[list, operator.add]

整体是三层嵌套:

  ┌─ 1. 外层 Plan-Execute 循环 (受 max_plan_iterations 约束) ────────────────────┐
  │  planner ──Send──> worker... ──> wave_review ──┬──> 下一波 (还有就绪步骤)    │
  │      ^                                        ├──> planner (有失败, 带反馈重规划)│
  │      └────────────────────────────────────────┴──> summarizer ──> END       │
  └────────────────────────────────────────────────────────────────────────────┘
  ┌─ 2. 中层 波次调度: 串行 / 并行都用 depends_on 表达 ──────────────────────────┐
  │  串行 = 有依赖边 (B.depends_on=[A])   并行 = 无依赖边                        │
  │  assign_workers 每次只派发「依赖全部完成」的步骤, 一波全部返回后才进入下一波 │
  └────────────────────────────────────────────────────────────────────────────┘
  ┌─ 3. 内层 Worker = Agent Loop (受 max_iterations 约束) ───────────────────────┐
  │  llm_call ──> should_continue ──┬──> tools ──> llm_call                      │
  │                                 └──> report ──> END  (正常结束 / 预算耗尽)   │
  └────────────────────────────────────────────────────────────────────────────┘

max iterations 的两层含义:
  * max_iterations       (worker 内层): 每个 worker 最多做多少次 LLM 调用。
                           计数器写在 worker 自己的 state 里, 在 should_continue 里判定,
                           到上限时走 report 节点「体面收尾」, 而不是抛 GraphRecursionError。
  * max_plan_iterations  (外层): planner 最多规划几轮。有失败/阻塞时才会重规划,
                           到上限后直接进 summarizer, 用已有结果交付。
  * recursion_limit      (LangGraph 原生硬上限): 兜底用, 防止图本身写错导致死循环。
                           它按 superstep 计数, 与业务语义无关, 所以不拿它当业务预算。
"""

from __future__ import annotations

import operator
from collections import defaultdict
from typing import Annotated, Any, Callable, Collection, Literal, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send
from pydantic import BaseModel, Field

# --------------------------------------------------------------------------- #
# 数据模型
# --------------------------------------------------------------------------- #

# worker 的三种终态: 正常完成 / 执行出错 / 迭代预算耗尽
StepStatus = Literal["done", "failed", "max_iterations"]


class PlanStep(BaseModel):
    """计划中的一个步骤。串行 / 并行完全由 depends_on 决定, 不需要额外的执行模式字段。"""

    id: str = Field(
        description="步骤唯一 id。重规划时如果想复用已完成步骤, 请保持 id 不变"
    )
    task: str = Field(description="交给 worker 的任务描述")
    worker: str = Field(default="generic", description="执行该步骤的 worker 名称")
    depends_on: list[str] = Field(
        default_factory=list,
        description="必须先完成的步骤 id。留空表示可以立刻并行执行",
    )


class Plan(BaseModel):
    """planner 的结构化输出。"""

    thought: str = Field(default="", description="为什么这样拆分")
    steps: list[PlanStep] = Field(description="步骤列表")


class StepResult(BaseModel):
    """worker 的产出。所有 worker 都往父图的 step_results 里追加这一结构。"""

    step_id: str
    status: StepStatus
    output: str = ""
    iterations: int = 0


# --------------------------------------------------------------------------- #
# State
# --------------------------------------------------------------------------- #


class PlanState(TypedDict):
    """父图 (orchestrator) 的 state。"""

    goal: str
    plan: list[PlanStep]
    plan_iteration: int  # 外层循环计数: 已经规划了几轮
    max_plan_iterations: int
    max_worker_iterations: int  # 下发给每个 worker 的内层预算
    # 与文档一致: 多个 worker 在同一个 superstep 并行写入, 用 operator.add 汇聚
    step_results: Annotated[list[StepResult], operator.add]
    progress_log: Annotated[list[str], operator.add]  # 可观测性: 每一波的执行记录
    wave_no: int  # 当前这一轮规划里的第几波
    reviewed_count: int  # wave_review 已经处理过的结果条数
    final_report: str
    stop_reason: str


class WorkerInput(TypedDict):
    """通过 Send 送给 worker 的私有输入 (每个 worker 各一份, 互不干扰)。"""

    step_id: str
    task: str
    context: str  # 上游结果的只读快照, 在派发那一刻生成
    max_iterations: int


class WorkerState(WorkerInput):
    """worker 子图内部的 state。"""

    messages: Annotated[list[AnyMessage], add_messages]
    iteration: int  # 内层循环计数: 已经做了几次 LLM 调用
    worker_stop_reason: str
    step_results: Annotated[list[StepResult], operator.add]


class WorkerOutput(TypedDict):
    """worker 子图对外只暴露这一个 key, 它与父图的 step_results 同名同 reducer, 所以能自动合并。"""

    step_results: Annotated[list[StepResult], operator.add]


# --------------------------------------------------------------------------- #
# 第 3 层: Worker = 带 max_iterations 的 Agent Loop
# --------------------------------------------------------------------------- #


def make_worker(
    llm: Any,
    tools: Collection[BaseTool],
    system_prompt: str = "你是一名严谨的执行者, 使用工具完成任务, 完成后直接给出结论。",
) -> StateGraph:
    """把文档里的 agent loop (llm_call <-> tool_node) 包成一个可复用的 worker 子图。

    相比文档多出的三处:
      1. iteration 计数器: 每次 llm_call +1
      2. should_continue 先判预算: 到上限就不再调工具, 转去 report 收尾
      3. report 节点: 把循环结果转成 StepResult 写回父图, 同时标记是否因预算耗尽而停止
    """
    llm_with_tools = llm.bind_tools(list(tools))
    tools_by_name = {t.name: t for t in tools}

    def llm_call(state: WorkerState) -> dict:
        history = state.get("messages")
        opening: list = []
        if not history:
            # 首轮: 把任务和上游结果作为开场消息写入 state, 后续循环都基于它继续
            opening = [
                SystemMessage(content=system_prompt),
                HumanMessage(
                    content=(
                        f"[步骤 {state['step_id']}] {state['task']}\n\n"
                        f"上游步骤的结果:\n{state['context'] or '(无)'}"
                    )
                ),
            ]
            history = opening
        reply = llm_with_tools.invoke(history)
        return {
            "messages": [*opening, reply],
            "iteration": state.get("iteration", 0) + 1,
        }

    def tool_node(state: WorkerState) -> dict:
        out = []
        for call in state["messages"][-1].tool_calls:
            try:
                observation = str(tools_by_name[call["name"]].invoke(call["args"]))
            except Exception as exc:  # 工具出错不炸掉整个循环, 交还给 LLM 决定
                observation = f"工具执行失败: {exc}"
            out.append(ToolMessage(content=observation, tool_call_id=call["id"]))
        return {"messages": out}

    def should_continue(state: WorkerState) -> Literal["tools", "report"]:
        # 先判预算: 保证 LLM 调用次数永远不会超过 max_iterations
        if state["iteration"] >= state["max_iterations"]:
            return "report"
        if state["messages"][-1].tool_calls:
            return "tools"
        return "report"

    def report(state: WorkerState) -> WorkerOutput:
        last = state["messages"][-1]
        exhausted = state["iteration"] >= state["max_iterations"] and bool(
            last.tool_calls
        )
        content = last.content if isinstance(last.content, str) else str(last.content)
        return {
            "step_results": [
                StepResult(
                    step_id=state["step_id"],
                    status="max_iterations" if exhausted else "done",
                    output=content if content else "(模型没有给出文本结论)",
                    iterations=state["iteration"],
                )
            ],
            "worker_stop_reason": "max_iterations" if exhausted else "finished",
        }

    builder = StateGraph(WorkerState, input=WorkerInput, output=WorkerOutput)
    builder.add_node("llm_call", llm_call)
    builder.add_node("tools", tool_node)
    builder.add_node("report", report)
    builder.add_edge(START, "llm_call")
    builder.add_conditional_edges("llm_call", should_continue, ["tools", "report"])
    builder.add_edge("tools", "llm_call")
    builder.add_edge("report", END)
    return builder.compile()


def _guarded(worker: Any) -> Callable[[dict], dict]:
    """给 worker 套一层保护: worker 抛异常时产出 failed 结果, 这样同波的其它 worker 不会白跑。"""

    def run(state: dict) -> dict:
        budget = state.get("max_iterations", 8)
        try:
            # recursion_limit 只是兜底硬上限: 每轮循环最多占 2 个 superstep (llm_call + tools)
            return worker.invoke(
                dict(state), config={"recursion_limit": 2 * budget + 2}
            )
        except Exception as exc:
            return {
                "step_results": [
                    StepResult(
                        step_id=state["step_id"],
                        status="failed",
                        output=f"worker 异常: {exc}",
                    )
                ]
            }

    return run


# --------------------------------------------------------------------------- #
# 第 2 层: 波次调度 (串行 / 并行)
# --------------------------------------------------------------------------- #


def _latest_results(state: PlanState) -> dict[str, StepResult]:
    """step_id -> 最近一次结果 (同一个 id 被重做时, 后写的覆盖先写的)。"""
    return {r.step_id: r for r in state.get("step_results", [])}


def ready_steps(state: PlanState) -> list[PlanStep]:
    """当前可以执行的步骤 = 还没执行过 + 所有依赖都是 done。返回的列表就是「这一波」。"""
    done = _latest_results(state)
    ready = []
    for step in state.get("plan", []):
        if (
            step.id in done
        ):  # 执行过 (无论成败) 的步骤不自动重跑, 要不要重做由 planner 决定
            continue
        if all(d in done and done[d].status == "done" for d in step.depends_on):
            ready.append(step)
    return ready


def assign_workers(state: PlanState, worker_names: Collection[str]) -> list[Send] | str:
    """条件边函数: 决定「派发下一波」还是「结束 / 重规划」。

    返回 Send 列表时, LangGraph 会在同一个 superstep 里并行启动这些 worker;
    它们全部写完 step_results 之后, 下一个节点 (wave_review) 才会执行 —— 天然的 barrier。
    """
    ready = ready_steps(state)
    if ready:
        done = _latest_results(state)
        sends = []
        for step in ready:
            context = "\n".join(f"[{d}] {done[d].output}" for d in step.depends_on)
            target = step.worker if step.worker in worker_names else "generic"
            sends.append(
                Send(
                    target,
                    WorkerInput(
                        step_id=step.id,
                        task=step.task,
                        context=context,
                        max_iterations=state["max_worker_iterations"],
                    ),
                )
            )
        return sends

    # 没有就绪步骤, 只可能是下面几种情况
    plan = state.get("plan", [])
    if not plan:
        return "summarizer"  # planner 产出了无效计划
    done = _latest_results(state)
    if all(s.id in done and done[s.id].status == "done" for s in plan):
        return "summarizer"  # 全部完成
    if state["plan_iteration"] >= state["max_plan_iterations"]:
        return "summarizer"  # 外层预算用尽: 不再重规划, 带着已有结果收尾
    return "planner"  # 有失败 / 被阻塞的步骤 -> 带着反馈重规划 (外层循环)


def validate_plan(plan: Plan, worker_names: Collection[str]) -> None:
    """LLM 生成的计划不可信, 使用前做三道检查: id 唯一、依赖存在、无环。"""
    ids = [s.id for s in plan.steps]
    if len(ids) != len(set(ids)):
        raise ValueError("步骤 id 重复")
    for step in plan.steps:
        unknown = set(step.depends_on) - set(ids)
        if unknown:
            raise ValueError(f"步骤 {step.id} 依赖了不存在的步骤 {sorted(unknown)}")
        if step.worker not in worker_names:
            raise ValueError(f"步骤 {step.id} 指定了未注册的 worker: {step.worker}")
    waiting = {s.id: set(s.depends_on) for s in plan.steps}
    children: dict[str, list[str]] = defaultdict(list)
    for sid, deps in waiting.items():
        for dep in deps:
            children[dep].append(sid)
    queue = [sid for sid, deps in waiting.items() if not deps]
    seen = 0
    while queue:
        node = queue.pop()
        seen += 1
        for child in children[node]:
            waiting[child].discard(node)
            if not waiting[child]:
                queue.append(child)
    if seen != len(ids):
        raise ValueError("计划存在循环依赖")


# --------------------------------------------------------------------------- #
# 第 1 层: 外层 Plan-Execute 循环
# --------------------------------------------------------------------------- #

PLANNER_SYSTEM = """你是任务规划器。把用户目标拆分成可以交给 worker 执行的步骤。

可用 worker: {workers}

规则:
1. 两个步骤如果没有真实的依赖关系, 就不要加 depends_on —— 它们会被并行执行。
2. 只有当步骤 B 必须用到步骤 A 的产出时, 才写 B.depends_on = ["A"]。
3. 每个步骤的 task 要自包含: worker 看不到对话历史, 只能看到自己的任务和上游结果。
4. 步骤 id 要简短稳定 (如 A, B, C)。"""

REPLAN_RULES = """

上一轮计划没有全部成功。请给出修正后的新计划:
- 已完成 (done) 的步骤: 保留原 id, 不要重做。
- 失败 (failed / max_iterations) 的步骤: 用新 id 重新描述, 把任务拆得更小或换一种做法。
- 未执行的步骤: 保留原 id, 按需调整依赖。"""


def make_planner(
    planner_llm: Any, worker_names: Collection[str]
) -> Callable[[PlanState], dict]:
    structured = planner_llm.with_structured_output(Plan)

    def planner(state: PlanState) -> dict:
        feedback = ""
        if state.get("plan_iteration", 0) > 0:  # 重规划: 把上一轮的执行结果喂回去
            done = _latest_results(state)
            lines = [
                f"- {s.id} [{done[s.id].status}] {done[s.id].output[:300]}"
                for s in state.get("plan", [])
                if s.id in done
            ]
            pending = [s.id for s in state.get("plan", []) if s.id not in done]
            feedback = "\n\n上一轮执行结果:\n" + "\n".join(lines)
            feedback += f"\n未执行的步骤: {pending or '无'}"
            feedback += REPLAN_RULES
        try:
            plan = structured.invoke(
                [
                    SystemMessage(
                        content=PLANNER_SYSTEM.format(workers=", ".join(worker_names))
                    ),
                    HumanMessage(content=state["goal"] + feedback),
                ]
            )
            validate_plan(plan, worker_names)
        except ValueError as exc:
            return {"plan": [], "stop_reason": f"invalid_plan: {exc}"}
        return {
            "plan": plan.steps,
            "plan_iteration": state.get("plan_iteration", 0) + 1,
            "wave_no": 0,
        }

    return planner


def wave_review(state: PlanState) -> dict:
    """波次屏障: 每一波的所有 worker 都返回后执行一次, 记录本波完成了什么。"""
    results = state.get("step_results", [])
    fresh = results[state.get("reviewed_count", 0) :]
    line = (
        f"第 {state['plan_iteration']} 轮规划 / 第 {state.get('wave_no', 0) + 1} 波: "
        + ", ".join(f"{r.step_id}[{r.status},{r.iterations}次]" for r in fresh)
    )
    return {
        "progress_log": [line],
        "wave_no": state.get("wave_no", 0) + 1,
        "reviewed_count": len(results),
    }


def summarizer(state: PlanState) -> dict:
    results = _latest_results(state)
    plan = state.get("plan", [])
    plan_ids = {s.id for s in plan}
    all_done = bool(plan) and all(
        s.id in results and results[s.id].status == "done" for s in plan
    )

    if state.get("stop_reason"):
        reason = state["stop_reason"]  # planner 已给出明确原因 (如 invalid_plan)
    elif all_done:
        reason = "completed"
    elif state.get("plan_iteration", 0) >= state.get("max_plan_iterations", 0):
        reason = "max_plan_iterations"
    else:
        reason = "stopped_with_failures"

    parts = []
    for step in plan:
        r = results.get(step.id)
        if r is None:
            parts.append(f"### [{step.id}] {step.task}\n状态: 未执行")
        else:
            parts.append(
                f"### [{step.id}] {step.task}\n状态: {r.status} ({r.iterations} 次迭代)\n{r.output}"
            )
    for sid, r in results.items():  # 历史轮次里已被替换掉的步骤, 也保留在报告里
        if sid not in plan_ids:
            parts.append(
                f"### [{sid}] (来自之前的规划轮次)\n状态: {r.status}\n{r.output}"
            )
    return {"final_report": "\n\n".join(parts), "stop_reason": reason}


def build_plan_agent(planner_llm: Any, workers: dict[str, Any]) -> Any:
    """组装整张图。workers: 名称 -> make_worker(...) 产出的子图, 其中必须包含 'generic'。"""
    if "generic" not in workers:
        raise ValueError("workers 中必须有名为 'generic' 的 worker")
    names = list(workers)

    def route(state: PlanState):
        return assign_workers(state, names)

    builder = StateGraph(PlanState)
    builder.add_node("planner", make_planner(planner_llm, names))
    for name, subgraph in workers.items():
        builder.add_node(name, _guarded(subgraph))
    builder.add_node("wave_review", wave_review)
    builder.add_node("summarizer", summarizer)

    builder.add_edge(START, "planner")
    # planner 和 wave_review 共用同一个派发函数: 规划完派第一波, 每波结束后派下一波
    builder.add_conditional_edges("planner", route, ["summarizer", *names])
    for name in names:
        builder.add_edge(name, "wave_review")
    builder.add_conditional_edges(
        "wave_review", route, ["planner", "summarizer", *names]
    )
    builder.add_edge("summarizer", END)
    return builder.compile()


def run(
    agent: Any,
    goal: str,
    *,
    max_plan_iterations: int = 3,
    max_worker_iterations: int = 5,
) -> PlanState:
    """便捷入口: 填好默认值后运行。两层业务预算 + 一个图级硬上限一起传入。"""
    recursion_limit = max_plan_iterations * (12 * max_worker_iterations + 6) + 4
    return agent.invoke(
        {
            "goal": goal,
            "plan": [],
            "plan_iteration": 0,
            "max_plan_iterations": max_plan_iterations,
            "max_worker_iterations": max_worker_iterations,
            "step_results": [],
            "progress_log": [],
            "wave_no": 0,
            "reviewed_count": 0,
            "final_report": "",
            "stop_reason": "",
        },
        config={"recursion_limit": recursion_limit},
    )
