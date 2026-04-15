import json
import re

from agent_framework import (
    Case,
    Default,
    FunctionExecutor,
    WorkflowBuilder,
    WorkflowContext,
)

from app.agent import create_classifier_agent, create_responder_agent, load_handbook
from app.models import (
    ActionTaken,
    ClassificationResult,
    Intent,
    Sentiment,
    SupportRequestResult,
    Urgency,
)


class SupportRequestProcessor:
    """Orchestrates a multi-agent MAF workflow to process customer support requests.

    The workflow has three stages:
    1. Classify — a classifier agent analyses the customer message and produces
       structured intent / sentiment / urgency metadata.
    2. Route — a switch-case edge group sends the classification to one of three
       handler executors (escalation, clarification, or standard response).
    3. Respond — the chosen handler calls a responder agent with the appropriate
       context and yields a SupportRequestResult as the workflow output.
    """

    def __init__(self) -> None:
        self._handbook = load_handbook()
        self._classifier = create_classifier_agent()
        self._responder = create_responder_agent(self._handbook)

    async def process(self, customer_message: str) -> SupportRequestResult:
        workflow = self._build_workflow()
        run_result = await workflow.run(customer_message)
        outputs = run_result.get_outputs()

        if outputs and isinstance(outputs[0], SupportRequestResult):
            return outputs[0]

        # Fallback — should not normally be reached
        return SupportRequestResult(
            intent=Intent.Unclear,
            sentiment=Sentiment.Neutral,
            urgency=Urgency.Low,
            reasoning=["Workflow completed but did not produce a structured result."],
            action_taken=ActionTaken.None_,
            customer_facing_response=(
                "We received your message and will get back to you shortly."
            ),
            recommended_next_action="Review workflow execution logs.",
        )

    # --------------------------------------------------------------------- #
    #  Workflow construction
    # --------------------------------------------------------------------- #

    def _build_workflow(self):
        classify_exec = FunctionExecutor(
            self._classify,
            id="classify",
            input=str,
            output=ClassificationResult,
        )
        escalation_exec = FunctionExecutor(
            self._handle_escalation,
            id="handle_escalation",
            input=ClassificationResult,
            workflow_output=SupportRequestResult,
        )
        clarification_exec = FunctionExecutor(
            self._handle_clarification,
            id="handle_clarification",
            input=ClassificationResult,
            workflow_output=SupportRequestResult,
        )
        response_exec = FunctionExecutor(
            self._generate_response,
            id="generate_response",
            input=ClassificationResult,
            workflow_output=SupportRequestResult,
        )

        builder = WorkflowBuilder(
            name="SupportWorkflow",
            description="Classify → route → respond customer support workflow",
            start_executor=classify_exec,
            output_executors=[escalation_exec, clarification_exec, response_exec],
        )

        builder.add_switch_case_edge_group(
            source=classify_exec,
            cases=[
                Case(
                    condition=lambda msg: getattr(msg, "needs_escalation", False),
                    target=escalation_exec,
                ),
                Case(
                    condition=lambda msg: getattr(msg, "needs_clarification", False),
                    target=clarification_exec,
                ),
                Default(target=response_exec),
            ],
        )

        return builder.build()

    # --------------------------------------------------------------------- #
    #  Executor functions (called by the workflow engine)
    # --------------------------------------------------------------------- #

    async def _classify(self, message: str, ctx: WorkflowContext) -> None:
        """Call the classifier agent and forward a ClassificationResult."""
        session = self._classifier.create_session()
        response = await self._classifier.run(message, session=session)
        text = response.text.strip()

        text = _extract_json(text)

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = {
                "intent": "Unclear",
                "sentiment": "Neutral",
                "urgency": "Medium",
                "needs_clarification": True,
                "needs_escalation": False,
                "key_details": [],
                "missing_info": ["Could not parse classifier output"],
            }

        classification = ClassificationResult(
            intent=_safe_enum(Intent, data.get("intent"), Intent.Unclear),
            sentiment=_safe_enum(Sentiment, data.get("sentiment"), Sentiment.Neutral),
            urgency=_safe_enum(Urgency, data.get("urgency"), Urgency.Low),
            needs_clarification=bool(data.get("needs_clarification", False)),
            needs_escalation=bool(data.get("needs_escalation", False)),
            key_details=data.get("key_details", []),
            missing_info=data.get("missing_info", []),
            raw_message=message,
        )

        await ctx.send_message(classification)

    async def _handle_escalation(
        self, message: ClassificationResult, ctx: WorkflowContext
    ) -> None:
        """Generate an escalation response and yield the final result."""
        prompt = (
            "The following customer request has been flagged for escalation.\n\n"
            "Customer's original message:\n---\n"
            f"{message.raw_message}\n---\n\n"
            f"Classification:\n"
            f"- Intent: {message.intent.value}\n"
            f"- Sentiment: {message.sentiment.value}\n"
            f"- Urgency: High (escalation required)\n"
            f"- Key details: {_join(message.key_details)}\n\n"
            "Write a response that:\n"
            "1. Acknowledges the customer's concern empathetically\n"
            "2. Lets them know their case is being escalated to a senior support "
            "team member\n"
            "3. Sets expectations — the senior team responds within roughly "
            "4 business hours on weekdays\n"
            "4. Does NOT try to resolve the issue — just acknowledge and escalate\n"
            "5. Keeps the tone professional and caring"
        )

        session = self._responder.create_session()
        response = await self._responder.run(prompt, session=session)

        reasoning = [
            f"Detected intent: {message.intent.value}",
            f"Customer sentiment: {message.sentiment.value}",
            "Escalation triggered: " + _escalation_reasons(message),
            "Routing to senior support team.",
        ]

        result = SupportRequestResult(
            intent=message.intent,
            sentiment=message.sentiment,
            urgency=Urgency.High,
            reasoning=reasoning,
            action_taken=ActionTaken.EscalatedToHuman,
            customer_facing_response=response.text.strip(),
            recommended_next_action=(
                "Senior support team to review and respond within "
                "4 business hours."
            ),
        )
        await ctx.yield_output(result)

    async def _handle_clarification(
        self, message: ClassificationResult, ctx: WorkflowContext
    ) -> None:
        """Ask the customer for missing information before proceeding."""
        prompt = (
            "The following customer request needs clarification before we can "
            "help.\n\n"
            "Customer's original message:\n---\n"
            f"{message.raw_message}\n---\n\n"
            f"Classification:\n"
            f"- Intent: {message.intent.value}\n"
            f"- Sentiment: {message.sentiment.value}\n"
            f"- Key details provided: {_join(message.key_details)}\n"
            f"- Missing information: {_join(message.missing_info)}\n\n"
            "Write a response that:\n"
            "1. Acknowledges what the customer said\n"
            "2. Asks for the specific missing information listed above\n"
            "3. Explains briefly why you need it so you can look into their case\n"
            "4. Keeps the tone friendly and helpful\n"
            "5. Does NOT guess or make assumptions about their situation"
        )

        session = self._responder.create_session()
        response = await self._responder.run(prompt, session=session)

        reasoning = [
            f"Detected intent: {message.intent.value}",
            f"Customer sentiment: {message.sentiment.value}",
            f"Missing information: {_join(message.missing_info)}",
            "Requesting clarification before proceeding.",
        ]

        result = SupportRequestResult(
            intent=message.intent,
            sentiment=message.sentiment,
            urgency=message.urgency,
            reasoning=reasoning,
            action_taken=ActionTaken.ClarificationRequested,
            customer_facing_response=response.text.strip(),
            recommended_next_action=(
                "Wait for customer reply with requested details, then re-process."
            ),
        )
        await ctx.yield_output(result)

    async def _generate_response(
        self, message: ClassificationResult, ctx: WorkflowContext
    ) -> None:
        """Generate a standard policy-aware support response."""
        action_hint = _action_instruction(message)

        prompt = (
            "Handle this customer support request.\n\n"
            "Customer's original message:\n---\n"
            f"{message.raw_message}\n---\n\n"
            f"Classification:\n"
            f"- Intent: {message.intent.value}\n"
            f"- Sentiment: {message.sentiment.value}\n"
            f"- Urgency: {message.urgency.value}\n"
            f"- Key details: {_join(message.key_details)}\n\n"
            f"{action_hint}\n\n"
            "Write a complete, helpful response following the support handbook "
            "policies."
        )

        session = self._responder.create_session()
        response = await self._responder.run(prompt, session=session)

        action_taken = _determine_action(message.intent)

        reasoning = [
            f"Detected intent: {message.intent.value}",
            f"Customer sentiment: {message.sentiment.value}",
            f"Urgency level: {message.urgency.value}",
            f"Key details: {_join(message.key_details)}",
            f"Action taken: {action_taken.value}",
        ]

        result = SupportRequestResult(
            intent=message.intent,
            sentiment=message.sentiment,
            urgency=message.urgency,
            reasoning=reasoning,
            action_taken=action_taken,
            customer_facing_response=response.text.strip(),
            recommended_next_action=_next_action(message.intent),
        )
        await ctx.yield_output(result)


# ------------------------------------------------------------------ #
#  Helpers
# ------------------------------------------------------------------ #


def _extract_json(text: str) -> str:
    """Pull a JSON object out of text that may contain markdown fences."""
    match = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0).strip()
    return text


def _safe_enum(enum_cls, value, default):
    """Return an enum member by value, falling back to *default*."""
    try:
        return enum_cls(value)
    except (ValueError, KeyError):
        return default


def _join(items: list[str]) -> str:
    return ", ".join(items) if items else "None provided"


def _escalation_reasons(c: ClassificationResult) -> str:
    reasons: list[str] = []
    if c.sentiment == Sentiment.Angry:
        reasons.append("angry customer tone")
    if c.urgency == Urgency.High:
        reasons.append("high urgency")
    for detail in c.key_details:
        low = detail.lower()
        if any(w in low for w in ("manager", "supervisor", "escalat")):
            reasons.append("explicit escalation request")
        if any(w in low for w in ("lawyer", "legal", "gdpr", "chargeback", "dispute")):
            reasons.append("legal/dispute mention")
        if any(w in low for w in ("third time", "3rd time", "three times")):
            reasons.append("repeated unresolved contact")
    return ", ".join(reasons) if reasons else "escalation criteria met per classification"


def _action_instruction(c: ClassificationResult) -> str:
    """Return intent-specific handling instructions for the responder agent."""
    instructions = {
        Intent.Refund: (
            "This is a refund request. Based on our policy:\n"
            "- First month, low usage: approve the refund easily\n"
            "- After first month: check for service outage, billing error, "
            "or first-time polite customer\n"
            "- Do not refund multiple months for 'forgot to cancel' — at most "
            "the most recent month as goodwill\n"
            "- One goodwill refund per customer per year\n"
            "- Refunds go to original payment method, 5-7 business days\n"
            "Reference the specific policy that applies."
        ),
        Intent.Cancellation: (
            "This is a cancellation-related request. Based on our policy:\n"
            "- If they want to cancel, process it — do not try to retain\n"
            "- Cancellation is immediate but access continues until end of "
            "billing period\n"
            "- Data retained ~90 days after cancellation\n"
            "- We do not have a pause feature — be honest about this\n"
            "- If they want to export data first, point them to the self-serve "
            "export tool in settings\n"
            "Address their specific questions about the cancellation process."
        ),
        Intent.Question: (
            "This is a general question. Answer it accurately based on the "
            "handbook:\n"
            "- Plans: Basic ~$10/mo, Premium ~$50/mo, API is Premium-only\n"
            "- Enterprise tier is no longer sold — direct to sales if asked\n"
            "- Do not invent features or capabilities\n"
            "Give a clear, direct answer."
        ),
        Intent.Complaint: (
            "This is a complaint. Handle with extra care:\n"
            "- Acknowledge their frustration first\n"
            "- Do not be defensive\n"
            "- If there is a specific issue, address it\n"
            "- If it is general dissatisfaction, empathize and ask how you can "
            "help\n"
            "- If a specific ask is buried in the complaint, address it too"
        ),
        Intent.Unclear: (
            "The customer's intent is unclear. Try to:\n"
            "- Acknowledge what they have said\n"
            "- Address any aspects you can identify\n"
            "- Gently ask for clarification on what they need\n"
            "- Do not guess or assume"
        ),
    }
    return instructions.get(c.intent, instructions[Intent.Unclear])


def _determine_action(intent: Intent) -> ActionTaken:
    return {
        Intent.Refund: ActionTaken.RefundTicketCreated,
        Intent.Cancellation: ActionTaken.CancellationTicketCreated,
        Intent.Question: ActionTaken.ReplySent,
        Intent.Complaint: ActionTaken.ReplySent,
        Intent.Unclear: ActionTaken.ReplySent,
    }.get(intent, ActionTaken.ReplySent)


def _next_action(intent: Intent) -> str | None:
    return {
        Intent.Refund: (
            "Process refund if approved; monitor for completion in "
            "5-7 business days."
        ),
        Intent.Cancellation: "Verify cancellation was processed in the system.",
        Intent.Complaint: (
            "Monitor for follow-up and check if issue was resolved."
        ),
    }.get(intent)
