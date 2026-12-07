import json

from fastapi import APIRouter, Request
from opentelemetry.sdk.trace.export import SpanExporter
from pydantic import BaseModel, Field

from thesischeck import llm, store
from thesischeck.config import Config, Models

router = APIRouter()


class DemoClaims(BaseModel):
    claims: list[str] = Field(min_length=1)


class TickerArgs(BaseModel):
    ticker: str


class DemoFinding(BaseModel):
    claim: str
    status: str
    source: str


def get_demo_facts(args: TickerArgs) -> str:
    return json.dumps({"ticker": args.ticker, "revenue_growth_yoy": 0.12, "source": "demo"})


def fake_models() -> Models:
    return Models(
        parse="fake/parse",
        extract="fake/extract",
        research="fake/research",
        write="fake/write",
        chat="fake/chat",
        judge="fake/judge",
        embed="fake/embed",
    )


def run_demo(config: Config, exporter: SpanExporter | None = None) -> store.Run:
    """Run two fake roles and one tool call, export the spans, and return the stored run."""
    config = config.model_copy(update={"models": fake_models()})
    llm.check_models(config)
    provider = llm.make_tracer_provider(config, exporter)
    con = store.connect(config.store_path)
    try:
        tracer = provider.get_tracer("thesischeck")
        with llm.open_run(config, con, tracer, kind="demo") as session:
            parse_prompt = llm.fill_prompt(
                llm.load_prompt("demo_parse"),
                {"ticker": "DEMO", "reason": "Revenue grows faster than costs."},
            )
            claims = llm.ask(session, "parse", parse_prompt, DemoClaims)
            research_prompt = llm.fill_prompt(
                llm.load_prompt("demo_research"), {"ticker": "DEMO", "claim": claims.claims[0]}
            )
            tool = llm.Tool(
                name="get_facts",
                description="Return stored facts for a ticker.",
                args=TickerArgs,
                call=get_demo_facts,
            )
            llm.run(session, "research", research_prompt, [tool], DemoFinding)
            run_id = session.run_id
        run = store.get_run(con, run_id or "")
    finally:
        con.close()
        provider.shutdown()
    if run is None:
        raise RuntimeError("The demo run is missing from the store.")
    return run


@router.post("/demo")
def post_demo(request: Request) -> store.Run:
    return run_demo(request.app.state.config, request.app.state.exporter)
