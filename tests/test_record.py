"""The record a call leaves: arguments checked in code before any webhook sees them, and
spelled fields checked against what the agent read back to the caller.

The read-back cases come from a real failure class: the agent spelled "V E R N O R" back,
the caller agreed, and the backend saved "Verner" from the caller-side transcript. Code
never rewrites a value: a near miss holds the save once and asks the backend, which sees
the whole conversation, including any correction the caller made.
"""

import pytest

from callctl.readback import Mismatch, letter_runs, mismatches, near_miss, plain
from callctl.spec import WebhookToolSpec
from callctl.tools import clean_args, recorder, webhook_schema


def tool(**params) -> WebhookToolSpec:
    return WebhookToolSpec(
        name="book_visit",
        description="Book the visit.",
        url="http://127.0.0.1:1/hook",
        parameters=params,
        required=[k for k in params if not k.startswith("opt_")],
    )


# --- checking arguments -----------------------------------------------------------------


def test_placeholders_and_unknown_names_never_reach_the_webhook():
    t = tool(name={"type": "string"}, opt_note={"type": "string"})
    args, problem = clean_args(t, {"name": " Sam ", "opt_note": "N/A", "secret": "x"})
    assert problem is None
    assert args == {"name": "Sam"}


@pytest.mark.parametrize("empty", ["", "null", "  undefined  ", None])
def test_an_empty_required_value_is_missing_and_the_webhook_is_not_called(empty):
    args, problem = clean_args(tool(name={"type": "string"}), {"name": empty})
    assert problem == "Not saved. missing: name. Ask the caller, then try again."


@pytest.mark.parametrize("word", ["Na", "none", "Unknown", "N/A"])
def test_a_required_field_keeps_words_that_can_be_real_answers(word):
    # A surname "Na", allergies "none": refusing these would loop the call forever.
    assert clean_args(tool(name={"type": "string"}), {"name": word}) == ({"name": word}, None)
    assert clean_args(tool(opt_name={"type": "string"}), {"opt_name": word}) == ({}, None)


def test_very_long_text_is_capped():
    args, _ = clean_args(tool(name={"type": "string"}), {"name": "x" * 5000})
    assert len(args["name"]) == 4000
    args, _ = clean_args(tool(name={"type": "string"}), {"name": "x" * 1000})
    assert len(args["name"]) == 1000  # ordinary notes pass whole


@pytest.mark.parametrize("word", ["none", "unknown", "None"])
def test_an_enum_choice_that_looks_like_a_placeholder_is_a_real_value(word):
    t = tool(level={"type": "string", "enum": ["none", "low", "unknown"]})
    assert clean_args(t, {"level": word}) == ({"level": word.lower()}, None)


@pytest.mark.parametrize(
    ("given", "sent"),
    [(True, "true"), ({"a": 1}, '{"a": 1}'), (["x", "y"], '["x", "y"]'), (42, "42")],
)
def test_other_values_in_a_text_field_arrive_as_readable_text(given, sent):
    assert clean_args(tool(note={"type": "string"}), {"note": given}) == ({"note": sent}, None)


@pytest.mark.parametrize("given", ["1,5", "12,34", "1,2345", "1_000"])
def test_a_comma_that_is_not_a_thousands_separator_is_refused(given):
    _, problem = clean_args(tool(n={"type": "number"}), {"n": given})
    assert problem and "n must be a number" in problem


def test_a_large_whole_number_arrives_exact():
    big = "12345678901234567891"
    assert clean_args(tool(n={"type": "integer"}), {"n": big}) == ({"n": int(big)}, None)


def test_a_tool_with_no_parameters_gets_its_arguments_as_sent():
    t = WebhookToolSpec(name="ping", description="Ping.", url="http://127.0.0.1:1/hook")
    assert clean_args(t, {"anything": "null", "n": 1}) == ({"anything": "null", "n": 1}, None)


def test_enum_values_match_case_insensitively_and_others_are_refused():
    t = tool(kind={"type": "string", "enum": ["repair", "install"]})
    assert clean_args(t, {"kind": "Install"}) == ({"kind": "install"}, None)
    args, problem = clean_args(t, {"kind": "maintenance"})
    assert "kind must be one of: repair, install" in problem


@pytest.mark.parametrize(
    ("kind", "given", "saved"),
    [
        ("integer", "3", 3),
        ("integer", 3.0, 3),
        ("integer", "1,200", 1200),
        ("number", "2.5", 2.5),
        ("boolean", "Yes", True),
        ("boolean", "no", False),
        ("boolean", False, False),
    ],
)
def test_numbers_and_booleans_are_converted_when_unambiguous(kind, given, saved):
    assert clean_args(tool(v={"type": kind}), {"v": given}) == ({"v": saved}, None)


@pytest.mark.parametrize(
    ("kind", "given", "why"),
    [
        ("integer", "2.5", "v must be a whole number"),
        ("integer", "three", "v must be a whole number"),
        ("number", "nan", "v must be a number"),
        ("number", True, "v must be a number"),
        ("boolean", "maybe", "v must be true or false"),
    ],
)
def test_bad_numbers_and_booleans_are_refused(kind, given, why):
    _, problem = clean_args(tool(v={"type": kind}), {"v": given})
    assert why in problem


async def test_the_handler_refuses_before_calling_the_webhook(tmp_path):
    from types import SimpleNamespace

    from callctl.store import Store

    store = Store(tmp_path)
    run_id = store.start_run("a1", "phone")
    results = []

    async def cb(result, **_kw):
        results.append(result)

    # The URL is unreachable: had the webhook been called, the error would say so.
    schema = webhook_schema(tool(name={"type": "string"}), {}, recorder(store, run_id))
    await schema.handler(SimpleNamespace(arguments={"name": "null"}, result_callback=cb))
    assert results == [{"error": "Not saved. missing: name. Ask the caller, then try again."}]
    [call] = store.tool_calls(run_id)
    assert call["ok"] is False
    store.close()


# --- read-backs -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "runs"),
    [
        ("That's T H A O, and the street is V-E-R-N-O-R.", ["thao", "vernor"]),
        ("So T, H, A, O. Got it.", ["thao"]),
        ("I have it. A B is short.", []),  # two letters are not a spelling
        ("I can do that, OK?", []),
        ("See you at 10 A.M. I have you down, Amy.", []),  # a time of day, not "AMI"
        ("See you at 10AM, Sam.", []),
        ("See you at ten A.M. I have you down, Amy.", []),  # an hour in words
        ("Around seven P M, ok.", []),
        ("That's S A M U E L.", ["samuel"]),  # the A M inside a name is not a time
        ("W I L L I A M S, and C A M P B E L L.", ["williams", "campbell"]),
        ("That's T H A O. I have that down.", ["thaoi"]),  # see readings()
        ("Between 2 P.M. I think and 4 P.M.", []),
        ("Your A C unit, ok.", []),
    ],
)
def test_letter_runs_find_only_what_the_agent_spelled(said, runs):
    assert letter_runs(said) == runs


@pytest.mark.parametrize(
    ("saved", "said"),
    [
        ("Thao", "That's T H A O. I have that down."),  # the "I" was a word
        ("Vernor", "V-E-R-N-O-R. A technician will call."),
        ("Maria", "I have M A R I A, is that right?"),  # the "A" was a letter
        ("Levi", "L E V I and your phone?"),
        ("Samuel", "That's S A M U E L."),
        ("Adams", "A D A M S, got it."),
    ],
)
def test_a_correct_spelling_is_never_held(saved, said):
    assert mismatches(spelled_tool("name"), {"name": saved}, said) == []


def spelled_tool(*names: str):
    return tool(**{n: {"type": "string", "spelled": True} for n in names})


def test_the_hard_name_case_is_held_with_the_read_back():
    t = spelled_tool("last_name", "street")
    said = "Let me confirm: last name T H A O, and the street V E R N O R. Is that right?"
    found = mismatches(t, {"last_name": "Thao", "street": "Verner"}, said)
    assert found == [Mismatch("street", "Verner", "vernor")]
    assert found[0].letters() == "V-E-R-N-O-R"


def test_a_read_back_one_field_matches_raises_no_doubt_about_another():
    t = spelled_tool("first", "last")
    assert mismatches(t, {"first": "Tao", "last": "Thao"}, "Last name T H A O.") == []


@pytest.mark.parametrize(
    ("saved", "said"),
    [("José", "That is J O S E."), ("O'Brien", "O B R I E N."), ("Smith-Jones", "S M I T H")],
)
def test_accents_apostrophes_and_hyphens_do_not_count_as_misses(saved, said):
    assert mismatches(spelled_tool("name"), {"name": saved}, said) == []
    assert plain("O'Brien") == "obrien"


def test_only_near_misses_count():
    assert near_miss("Verner", ["vernor"]) == "vernor"  # one letter off
    assert near_miss("Varnar", ["vernor"]) == "vernor"  # two off, in a longer word
    assert near_miss("Vern", ["vernor"]) is None  # too far
    assert near_miss("Berner", ["vernor"]) is None  # a different first letter
    assert near_miss("Lin", ["lynn"]) is None  # short words get one edit, this is two
    assert near_miss("Al", ["ab"]) is None  # under three letters


def test_two_equally_close_read_backs_are_not_guessed_between():
    assert near_miss("Smith", ["smyth", "smitt"]) is None


def test_nothing_is_held_without_a_read_back_or_on_unspelled_fields():
    assert mismatches(spelled_tool("street"), {"street": "Verner"}, "Thanks, booked.") == []
    assert mismatches(tool(street={"type": "string"}), {"street": "Verner"}, "V E R N O R") == []


async def held_handler(tmp_path, said: str, turn=None):
    from types import SimpleNamespace

    from callctl.store import Store

    store = Store(tmp_path)
    run_id = store.start_run("a1", "phone")
    notes: list[str] = []
    results: list = []
    schema = webhook_schema(
        spelled_tool("street"),
        {},
        recorder(store, run_id),
        lambda: said,
        notes.append,
        backend_turn=turn,
    )

    async def send(street):
        async def cb(result, **_kw):
            results.append(result)

        await schema.handler(SimpleNamespace(arguments={"street": street}, result_callback=cb))
        return results[-1]

    return store, send, notes


async def test_a_near_miss_is_held_once_then_whatever_comes_next_is_sent(tmp_path):
    store, send, notes = await held_handler(tmp_path, "The street is V E R N O R, right?")
    first = await send("Verner")
    # The letters are not repeated to the backend: a misread run must never be copied in.
    assert first["error"] == (
        "Not saved yet: street 'Verner' may differ from the spelling the agent read back."
        " Check the conversation: keep it if the caller confirmed it, otherwise use the"
        " spelling they confirmed (their own correction if they made one), then call"
        " book_visit again."
    )
    # The caller had corrected it: the backend sends the same value again, and it is sent
    # on (to an unreachable URL here, so the attempt shows as a connection error).
    second = await send("Verner")
    assert "Not saved yet" not in str(second)
    assert notes == [
        "Held book_visit: street 'Verner', read back as V-E-R-N-O-R.",
        "Saved street 'Verner' after the read-back check.",
    ]
    store.close()


async def test_a_value_matching_the_read_back_goes_straight_through(tmp_path):
    store, send, notes = await held_handler(tmp_path, "The street is V E R N O R, right?")
    result = await send("Vernor")
    assert "Not saved yet" not in str(result) and notes == []
    store.close()


@pytest.mark.parametrize(
    ("given", "saved"),
    [("1200 V-E-R-N-O-R", "1200 Vernor"), ("Apt 4B", "Apt 4B"), ("V E R N O R 12", "Vernor 12")],
)
def test_spelled_fields_keep_house_and_unit_numbers(given, saved):
    from callctl.tools import join_spelled

    assert join_spelled(given) == saved


async def test_two_sends_in_one_turn_are_both_held(tmp_path):
    response = [1]
    store, send, notes = await held_handler(
        tmp_path, "The street is V E R N O R, right?", turn=lambda: response[0]
    )
    first, second = await send("Verner"), await send("Verner")  # one backend response
    assert "Not saved yet" in first["error"] and "Not saved yet" in second["error"]
    assert notes == ["Held book_visit: street 'Verner', read back as V-E-R-N-O-R."]
    response[0] = 2  # the backend has read the hold and answers in a new response
    third = await send("Verner")
    assert "Not saved yet" not in str(third)
    store.close()


async def test_a_word_held_by_one_tool_is_not_held_again_by_the_next(tmp_path):
    from types import SimpleNamespace

    from callctl.store import Store

    store = Store(tmp_path)
    run_id = store.start_run("a1", "phone")
    holds: dict = {}
    response = [1]
    said = "The street is V E R N O R, right?"
    lookup, book = (
        webhook_schema(
            WebhookToolSpec(
                name=name,
                description=name,
                url="http://127.0.0.1:1/hook",
                parameters={"street": {"type": "string", "spelled": True}},
            ),
            {},
            recorder(store, run_id),
            lambda: said,
            None,
            holds,
            lambda: response[0],
        )
        for name in ("check_area", "book_visit")
    )
    out: list = []

    async def cb(result, **_kw):
        out.append(result)

    await lookup.handler(SimpleNamespace(arguments={"street": "Verner"}, result_callback=cb))
    response[0] = 2
    await book.handler(SimpleNamespace(arguments={"street": "Verner"}, result_callback=cb))
    assert "Not saved yet" in out[0]["error"] and "Not saved yet" not in str(out[1])
    store.close()


async def test_a_backend_that_reports_no_responses_cannot_loop_on_a_hold(tmp_path):
    store, send, notes = await held_handler(
        tmp_path, "The street is V E R N O R, right?", turn=lambda: 0
    )
    results = [await send("Verner") for _ in range(4)]
    assert ["Not saved yet" in str(r) for r in results] == [True, True, True, False]
    store.close()


async def test_a_refused_call_is_recorded_with_what_the_model_sent(tmp_path):
    from types import SimpleNamespace

    from callctl.store import Store

    store = Store(tmp_path)
    run_id = store.start_run("a1", "phone")
    schema = webhook_schema(tool(n={"type": "number"}), {}, recorder(store, run_id))

    async def cb(result, **_kw):
        pass

    await schema.handler(SimpleNamespace(arguments={"n": "313-555-1234"}, result_callback=cb))
    [saved] = store.tool_calls(run_id)
    assert saved["arguments"] == {"n": "313-555-1234"} and not saved["ok"]
    store.close()


def test_a_word_spelled_aloud_as_saved_is_never_held():
    # The caller corrected the agent, and the agent spelled the correction back.
    said = "On V E R N O R? | V E R N E R. Got it."
    assert mismatches(spelled_tool("street"), {"street": "Verner"}, said) == []


async def test_holds_are_limited_per_call_not_per_tool(tmp_path):
    from types import SimpleNamespace

    from callctl.store import Store

    store = Store(tmp_path)
    run_id = store.start_run("a1", "phone")
    holds: dict = {}
    schemas = [
        webhook_schema(
            WebhookToolSpec(
                name=name,
                description=name,
                url="http://127.0.0.1:1/hook",
                parameters={"street": {"type": "string", "spelled": True}},
            ),
            {},
            recorder(store, run_id),
            lambda: "The street is V E R N O R, right?",
            None,
            holds,
            lambda: 0,  # a backend that reports no responses
        )
        for name in ("check_area", "book_visit")
    ]
    out: list = []

    async def cb(result, **_kw):
        out.append(result)

    for schema in schemas * 3:
        await schema.handler(SimpleNamespace(arguments={"street": "Verner"}, result_callback=cb))
    assert ["Not saved yet" in str(r) for r in out] == [True, True, True, False, False, False]
    store.close()


def bundled_scenarios():
    from pathlib import Path

    import yaml

    agents = Path(__file__).resolve().parent.parent / "agents"
    for test in sorted(agents.glob("*/tests/*.yaml")):
        for expected in (yaml.safe_load(test.read_text()) or {}).get("expect_tools") or []:
            if expected.get("called") is False:  # the scenario expects no call at all
                continue
            yield pytest.param(
                test.parent.parent, expected, id=f"{test.parent.parent.name}/{test.stem}"
            )


@pytest.mark.parametrize(("agent_dir", "expected"), list(bundled_scenarios()))
def test_every_bundled_scenario_passes_the_argument_checks(agent_dir, expected):
    """What each scenario expects an agent to send must never be refused by clean_args:
    the checks guard against model mistakes, not against the agents we ship."""
    from callctl.spec import load_agent

    tools = {t.name: t for t in load_agent(str(agent_dir)).spec.tools}
    tool = tools[expected["name"]]
    args = dict(expected.get("args") or {})
    for k in tool.required:  # a scenario lists only the fields it checks; fill the rest
        p = tool.parameters[k]
        args.setdefault(k, p.enum[0] if p.enum else True if p.type == "boolean" else "x")
    _, problem = clean_args(tool, args)
    assert problem is None
