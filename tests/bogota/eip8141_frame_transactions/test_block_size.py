"""
Block size tests for
[EIP-8141: Frame Transaction](https://eips.ethereum.org/EIPS/eip-8141).

Frame data pays the calldata floor per byte, while a frame's other
fields — `mode`, `flags`, `target`, `limits` and `value` — are priced
by the per-frame cost alone, whatever width they encode at. A
transaction of `MAX_FRAMES` frames with the widest such fields and no
data therefore carries more bytes per gas than data may, and a block
of them holds more bytes than the floor rate bounds its gas limit to.
"""

from typing import Any, Dict

import pytest
from execution_testing import (
    EOA,
    Account,
    Address,
    Alloc,
    Block,
    BlockchainTestFiller,
    Environment,
    Fork,
    Frame,
    FrameOutcome,
    Header,
    Transaction,
)

from .helpers import APPROVE_ALL, as_sent
from .spec import Spec, ref_spec_8141

REFERENCE_SPEC_GIT_PATH = ref_spec_8141.git_path
REFERENCE_SPEC_VERSION = ref_spec_8141.version

pytestmark = [
    pytest.mark.valid_from("Bogota"),
    # A block of over a thousand transactions of `MAX_FRAMES` frames
    # takes minutes to fill and over a hundred megabytes of fixture.
    pytest.mark.slow,
]

BLOCK_GAS_LIMIT = 60_000_000
"""Gas limit of the block the transactions fill."""

FUNDING = 10**24
"""Balance the sender holds, covering the escrow of every transaction."""


def widest_frame(sender: Address, state_gas_limit: int) -> Frame:
    """
    Return a `SENDER` frame without data whose fields encode as wide as
    they can without adding to the transaction's gas.

    The target is explicit, and the sender, so the value carries no
    transfer cost. The value is the largest, which the frame never
    gets to check: with no execution budget it halts at its entry
    access, so it is charged nothing beyond the per-frame cost, and
    whatever state budget it declares goes unused and is refunded.
    """
    return Frame.sender(
        target=sender,
        value=2**256 - 1,
        gas_limit=0,
        state_gas_limit=state_gas_limit,
        outcome=FrameOutcome.HALT,
    )


@pytest.mark.parametrize(
    "state_budget",
    [
        pytest.param(0, id="no_state_budget"),
        pytest.param(BLOCK_GAS_LIMIT, id="state_budget_of_block"),
    ],
)
@pytest.mark.parametrize(
    "sender_kind",
    [
        pytest.param("contract", id="contract_sender"),
        pytest.param("eoa", id="eoa_sender"),
    ],
)
def test_block_of_widest_frames(
    blockchain_test: BlockchainTestFiller,
    pre: Alloc,
    fork: Fork,
    sender_kind: str,
    state_budget: int,
) -> None:
    """
    Fill a block at `BLOCK_GAS_LIMIT` with as many transactions of
    `MAX_FRAMES` widest frames as its execution capacity admits, and
    check that the block then carries more transaction bytes than the
    calldata floor rate allows the same gas.

    A contract sender approves from its own code and carries no proof
    frame. An EOA's leading proof frame prices its data at the floor
    and leaves one frame fewer to widen. The widened frames together
    declare `state_budget` of state gas, which widens their budgets
    too: the block checks that reservation against the state gas used
    before the transaction, which stays zero, and settlement refunds
    it, so it limits neither the count nor the gas used.
    """
    verify_overrides: Dict[str, Any] = {}
    if sender_kind == "contract":
        sender = EOA(
            pre.deploy_contract(code=APPROVE_ALL, balance=FUNDING), nonce=1
        )
        verify_overrides["code"] = APPROVE_ALL
    elif sender_kind == "eoa":
        sender = pre.fund_eoa(amount=FUNDING)
    else:
        raise ValueError(f"unknown sender kind: {sender_kind}")

    def verify_frame() -> Frame:
        return Frame.verify(
            gas_limit_delta=0, state_gas_limit=0, **verify_overrides
        )

    widened = Spec.MAX_FRAMES - len(as_sent(sender, [verify_frame()]))
    frame_state_budget = state_budget // widened

    def transaction() -> Transaction:
        # The receipt's cumulative gas runs across the block, so the
        # transaction's own total is left unpinned: the header pins the
        # block's.
        return Transaction(
            sender=sender,
            frames=[verify_frame()]
            + [
                widest_frame(sender, frame_state_budget)
                for _ in range(widened)
            ],
        ).resolve_frames(fork, pin_total_gas=False)

    first = transaction()
    assert first.frames is not None
    # The block admits a transaction per dimension. In execution, its
    # reservation is the intrinsic cost plus its frames' budgets, or the
    # floor where that is larger, and sets how many transactions fit.
    intrinsic = fork.frame_transaction_intrinsic_cost_calculator()(
        frames=first.frames,
        sender=sender,
        return_cost_deducted_prior_execution=True,
    )
    floor = fork.frame_transaction_data_floor_cost_calculator()
    execution_reservation = max(
        intrinsic + sum(int(frame.gas_limit) for frame in first.frames),
        floor(frames=first.frames, sender=sender),
    )
    count = BLOCK_GAS_LIMIT // execution_reservation
    txs = [first] + [transaction() for _ in range(count - 1)]

    # Every transaction settles alike, and none draws state gas, so the
    # header's gas is their execution gas summed.
    settlement = txs[0].frame_settlement(fork)
    assert settlement.state_gas == 0
    block_gas_used = count * settlement.block_header_gas_used()

    # The frames' bytes alone exceed what the floor rate lets the
    # block's gas carry as data: the widened fields are priced below it.
    floor_per_byte = floor(frames=[Frame.sender(data=b"\x00")]) - floor(
        frames=[Frame.sender()]
    )
    block_bytes = sum(tx.rlp_size() for tx in txs)
    assert block_bytes > BLOCK_GAS_LIMIT // floor_per_byte

    blockchain_test(
        pre=pre,
        blocks=[
            Block(
                txs=txs,
                gas_limit=BLOCK_GAS_LIMIT,
                header_verify=Header(gas_used=block_gas_used),
            )
        ],
        post={sender: Account(nonce=sender.nonce)},
        genesis_environment=Environment(gas_limit=BLOCK_GAS_LIMIT),
    )
