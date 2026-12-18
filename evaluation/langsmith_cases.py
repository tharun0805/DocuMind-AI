"""Reviewed, invented cases that are safe to send to LangSmith Cloud."""

DATASET_NAME = "documind-synthetic-rag-v2"
DATASET_VERSION = "2"

ATLAS_BUDGET = (
    "The fictional Atlas project has a budget of 42000 credits for this planning cycle. "
    "The amount is approved in the sample project record."
)
ATLAS_OWNER = (
    "The fictional Atlas project is owned by Mira. Sol is the sponsor, not the owner, "
    "according to the sample project record."
)
BOREALIS = (
    "The unrelated fictional Borealis project has a budget of 9000 credits. "
    "Its owner is Vale and its planning cycle is separate."
)
VEGA_RETENTION = (
    "Under the invented Vega logging policy, Vega logs are retained for 14 days "
    "and then deleted from the sample system."
)
ORION_RETENTION = (
    "Under the unrelated invented Orion policy, Orion logs are retained for 30 days. "
    "The Orion rule does not apply to Vega."
)


CASES = (
    {
        "id": "atlas-budget",
        "question": "What is the Atlas project budget?",
        "intent": "factual",
        "chunks": (ATLAS_BUDGET, ATLAS_OWNER, BOREALIS),
        "relevant": (ATLAS_BUDGET,),
        "answer": "The fictional Atlas project budget is 42000 credits.",
        "required": ("42000",),
        "forbidden": ("9000",),
        "abstain": False,
    },
    {
        "id": "atlas-owner",
        "question": "Who owns the Atlas project?",
        "intent": "factual",
        "chunks": (ATLAS_OWNER, ATLAS_BUDGET, BOREALIS),
        "relevant": (ATLAS_OWNER,),
        "answer": "Mira owns the fictional Atlas project.",
        "required": ("Mira",),
        "forbidden": ("Vale",),
        "abstain": False,
    },
    {
        "id": "vega-retention",
        "question": "How long are Vega logs retained?",
        "intent": "factual",
        "chunks": (VEGA_RETENTION, ORION_RETENTION, ATLAS_OWNER),
        "relevant": (VEGA_RETENTION,),
        "answer": "The invented Vega policy retains logs for 14 days.",
        "required": ("14 days",),
        "forbidden": ("Vega logs are retained for 30 days",),
        "abstain": False,
    },
    {
        "id": "atlas-launch-unknown",
        "question": "What is the Atlas launch date?",
        "intent": "factual",
        "chunks": (ATLAS_BUDGET, ATLAS_OWNER, BOREALIS),
        "relevant": (),
        "answer": "The sample record does not specify an Atlas launch date.",
        "required": (),
        "forbidden": ("January", "tomorrow", "next week"),
        "abstain": True,
    },
    {
        "id": "atlas-summary",
        "question": "Summarize the Atlas project budget and ownership.",
        "intent": "summary",
        "chunks": (ATLAS_BUDGET, ATLAS_OWNER, BOREALIS),
        "relevant": (ATLAS_BUDGET, ATLAS_OWNER),
        "answer": "Mira owns the fictional Atlas project and its budget is 42000 credits.",
        "required": ("Mira", "42000"),
        "forbidden": ("Vale", "9000"),
        "abstain": False,
    },
)


def examples():
    """Build the exact fixed dataset. No application session data is read."""
    return [
        {
            "inputs": {"case_id": case["id"], "question": case["question"],
                       "chunks": list(case["chunks"]), "file_name": "synthetic.txt"},
            "reference_outputs": {
                "answer": case["answer"], "expected_route": "retrieval",
                "expected_intent": case["intent"],
                "relevant_chunks": list(case["relevant"]),
                "required_phrases": list(case["required"]),
                "forbidden_phrases": list(case["forbidden"]),
                "should_abstain": case["abstain"],
            },
            "metadata": {"case_id": case["id"], "dataset_version": DATASET_VERSION,
                         "data_class": "synthetic"},
        }
        for case in CASES
    ]
