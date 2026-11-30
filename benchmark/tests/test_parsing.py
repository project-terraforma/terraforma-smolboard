from smolboard_benchmark.parsing import parse_prediction
from smolboard_benchmark.types import Prediction


def test_strict_parser_accepts_only_single_labels():
    accepted = {
        "MATCH": Prediction.MATCH,
        "match.": Prediction.MATCH,
        '"NO_MATCH"': Prediction.NO_MATCH,
        "Answer: no match": Prediction.NO_MATCH,
        "`NO-MATCH`": Prediction.NO_MATCH,
        "NOMATCH": Prediction.NO_MATCH,
        "NO_ MATCH": Prediction.NO_MATCH,
        "Answer: YES!": Prediction.MATCH,
        '"no."': Prediction.NO_MATCH,
        "NO///////": Prediction.NO_MATCH,
        "MATCH///////": Prediction.MATCH,
        "NO_MATCH<|im_": Prediction.NO_MATCH,
        "NO_MATCH<|/im": Prediction.NO_MATCH,
        "MATCH<|im_end|>": Prediction.MATCH,
        "MATCH<|im_end||": Prediction.MATCH,
    }
    for raw, expected in accepted.items():
        assert parse_prediction(raw) is expected
    for raw in (
        "Probably MATCH",
        "MATCH or NO_MATCH",
        '{"prediction":"MATCH"}',
        "////////",
        "No, the addresses differ",
        "YES/NO",
        "MATCH///////NO",
        "NO_MATCH<|im_> extra text",
        "",
        None,
    ):
        assert parse_prediction(raw) is Prediction.INVALID
