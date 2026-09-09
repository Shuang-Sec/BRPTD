"""公开攻击参数必须完整进入场景清单，支持固定参数复算。"""

from dataclasses import asdict

from brptd.simulation import ATTACKS, AttackParameters


def test_all_attack_parameters_are_recorded_without_hidden_defaults() -> None:
    parameters = AttackParameters()
    assert parameters.as_manifest_fragment() == asdict(parameters)


def test_public_attack_collection_has_five_supported_algorithms() -> None:
    assert ATTACKS == ("bias", "drift", "spike", "flip", "fang")
