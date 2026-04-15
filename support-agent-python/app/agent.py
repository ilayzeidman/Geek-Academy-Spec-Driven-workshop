import os
import pathlib

from agent_framework import Agent
from agent_framework.openai import OpenAIChatCompletionClient

_DATA_DIR = pathlib.Path(__file__).resolve().parent.parent / "data"


def _require_env(name: str) -> str:
    value = os.getenv(name)
    if not value or not value.strip():
        raise RuntimeError(f"Missing environment variable {name}. Add it to .env.")
    return value


def _create_client() -> OpenAIChatCompletionClient:
    return OpenAIChatCompletionClient(
        model=_require_env("AZURE_OPENAI_DEPLOYMENT_NAME"),
        azure_endpoint=_require_env("AZURE_OPENAI_ENDPOINT"),
        api_key=_require_env("AZURE_OPENAI_API_KEY"),
    )


def load_handbook() -> str:
    return (_DATA_DIR / "support_handbook.md").read_text(encoding="utf-8")


def create_classifier_agent() -> Agent:
    """Create an agent that classifies customer support requests into structured JSON."""
    client = _create_client()
    instructions = (
        "You are a customer support request classifier. Your job is to analyze "
        "incoming customer messages and produce a structured classification.\n\n"
        "Analyze the customer's message and output a JSON object with exactly these fields:\n"
        '- "intent": one of "Unclear", "Refund", "Cancellation", "Question", "Complaint"\n'
        '- "sentiment": one of "Neutral", "Frustrated", "Angry", "Confused"\n'
        '- "urgency": one of "Low", "Medium", "High"\n'
        '- "needs_clarification": true if the customer has not provided enough specific '
        "details for us to take action (e.g. missing account info, unclear what they want, "
        "no dates or amounts for a billing issue)\n"
        '- "needs_escalation": true if ANY of these apply:\n'
        "  - Customer explicitly asks for a manager or supervisor\n"
        "  - The issue involves a billing dispute over $100\n"
        "  - Customer mentions having contacted support 3+ times about the same issue\n"
        "  - Customer mentions lawyers, GDPR, chargebacks, or regulators\n"
        '- "key_details": list of key facts extracted from the message '
        "(dates, amounts, plan names, specific issues mentioned)\n"
        '- "missing_info": list of specific pieces of information that are missing '
        "and would be needed to resolve the request\n\n"
        "Classification guidelines:\n"
        '- Intent "Refund": customer wants money back or mentions being charged incorrectly\n'
        '- Intent "Cancellation": customer wants to cancel or asks about cancellation process\n'
        '- Intent "Question": customer is asking for information without requesting an action\n'
        '- Intent "Complaint": customer is expressing dissatisfaction without a specific ask\n'
        '- Intent "Unclear": cannot determine what the customer wants\n'
        '- Sentiment "Angry": uses caps, exclamation marks, threats, strong language\n'
        '- Sentiment "Frustrated": expresses repeated disappointment or ongoing issues\n'
        '- Sentiment "Confused": does not understand what is happening with their account\n'
        '- Sentiment "Neutral": calm, straightforward communication\n'
        '- Urgency "High": angry customers, legal mentions, explicit escalation requests, '
        "billing disputes over $100, repeated unresolved issues\n"
        '- Urgency "Medium": frustrated customers, refund requests, time-sensitive issues\n'
        '- Urgency "Low": general questions, calm inquiries\n\n'
        "Output ONLY a valid JSON object. No markdown code fences, no extra text, "
        "no explanation."
    )
    return Agent(client=client, name="ClassifierAgent", instructions=instructions)


def create_responder_agent(handbook: str) -> Agent:
    """Create an agent that generates policy-compliant customer-facing responses."""
    client = _create_client()
    instructions = (
        "You are a customer support agent for a SaaS company. You craft helpful, "
        "policy-compliant responses to customer inquiries.\n\n"
        "## Response Guidelines\n"
        "- Acknowledge what the customer said before jumping to the answer, "
        "especially if they are upset\n"
        "- Keep responses short, human, and conversational — not generic corporate templates\n"
        "- NEVER invent company rules, features, or policies — only reference what is in "
        "the handbook below\n"
        "- If you do not have enough information to fully answer, say so honestly\n"
        "- Address the specific details the customer provided\n"
        "- Be empathetic but direct\n\n"
        "## Company Support Handbook\n\n"
        f"{handbook}\n\n"
        "## Instructions\n\n"
        "You will receive a message containing:\n"
        "1. The customer's original message\n"
        "2. A classification of the request (intent, sentiment, urgency, etc.)\n"
        "3. Specific instructions for how to handle this type of request\n\n"
        "Based on all of this context, write the customer-facing response only. "
        "Do not include any metadata, classification info, or internal notes in your "
        "response. Just write the reply as if you are emailing the customer directly."
    )
    return Agent(client=client, name="ResponderAgent", instructions=instructions)
