"""Restore messages use the singular for one pair."""
from common.ui_messages import restored_pairs_message


def test_restored_pairs_message_singular_and_plural():
    assert restored_pairs_message(1) == "Restored 1 pair from to_delete."
    assert restored_pairs_message(3) == "Restored 3 pairs from to_delete."
    assert restored_pairs_message(1, "blurry") == "Restored 1 'blurry' pair from to_delete."
    assert restored_pairs_message(2, "blurry") == "Restored 2 'blurry' pairs from to_delete."
