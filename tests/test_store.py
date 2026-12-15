"""Tests for the SQLite run store."""

from agentforge.store import RunStore
from agentforge.engine import Event


def test_run_lifecycle():
    store = RunStore()
    store.create_run("r1", "my-workflow")
    run = store.get_run("r1")
    assert run["name"] == "my-workflow"
    assert run["status"] == "running"

    store.update_run_status("r1", "completed")
    assert store.get_run("r1")["status"] == "completed"
    assert store.get_run("missing") is None


def test_list_runs_filters_by_status():
    store = RunStore()
    store.create_run("r1", "a")
    store.create_run("r2", "b")
    store.update_run_status("r2", "paused")
    assert {r["id"] for r in store.list_runs()} == {"r1", "r2"}
    assert [r["id"] for r in store.list_runs("paused")] == ["r2"]


def test_event_append_and_readback():
    store = RunStore()
    store.create_run("r1", "w")
    store.append_event(Event(seq=0, run_id="r1", type="workflow_started",
                             payload={"a": 1}, ts=1.0))
    store.append_event(Event(seq=1, run_id="r1", type="step_completed",
                             payload={"b": [1, 2]}, ts=2.0))
    events = store.get_events("r1")
    assert len(events) == 2
    assert events[0].type == "workflow_started"
    assert events[0].payload == {"a": 1}
    assert events[1].payload == {"b": [1, 2]}
    assert store.count_events("r1") == 2
    assert store.get_events("other") == []


def test_checkpoint_roundtrip():
    store = RunStore()
    store.create_run("r1", "w")
    assert store.load_checkpoint("r1") is None
    store.save_checkpoint("r1", 2, {"x": 1, "nested": {"y": [1]}})
    loaded = store.load_checkpoint("r1")
    assert loaded["step_index"] == 2
    assert loaded["state"] == {"x": 1, "nested": {"y": [1]}}
    # Overwrite keeps the latest.
    store.save_checkpoint("r1", 3, {"x": 2})
    assert store.load_checkpoint("r1")["state"] == {"x": 2}


def test_approval_lifecycle():
    store = RunStore()
    store.create_run("r1", "w")
    aid = store.save_approval("r1", "gate", "Ship it?", {"plan": "v2"})
    pending = store.pending_approvals("r1")
    assert len(pending) == 1
    assert pending[0]["id"] == aid
    assert pending[0]["context"] == {"plan": "v2"}
    assert pending[0]["decision"] is None

    store.resolve_approval(aid, {"verdict": "approve"})
    assert store.pending_approvals("r1") == []
    # Resolved approvals are still queryable across runs.
    assert store.pending_approvals() == []


def test_count_pending_approvals():
    store = RunStore()
    store.create_run("r1", "w")
    store.create_run("r2", "w")
    assert store.count_pending_approvals() == 0
    first = store.save_approval("r1", "gate", "Ship it?")
    store.save_approval("r1", "gate2", "Deploy?")
    store.save_approval("r2", "gate", "Ship it?")
    assert store.count_pending_approvals() == 3
    assert store.count_pending_approvals("r1") == 2
    assert store.count_pending_approvals("missing") == 0
    store.resolve_approval(first, {"verdict": "approve"})
    assert store.count_pending_approvals() == 2
    assert store.count_pending_approvals("r1") == 1


def test_delete_run_removes_related_rows():
    store = RunStore()
    store.create_run("r1", "a")
    store.create_run("r2", "b")
    store.append_event(Event(seq=0, run_id="r1", type="workflow_started",
                             payload={}, ts=1.0))
    store.save_checkpoint("r1", 1, {"x": 1})
    store.save_approval("r1", "gate", "Ship it?")
    assert store.delete_run("r1") is True
    assert store.get_run("r1") is None
    assert store.get_events("r1") == []
    assert store.load_checkpoint("r1") is None
    assert store.pending_approvals("r1") == []
    # The other run is untouched, and a second delete reports False.
    assert store.get_run("r2") is not None
    assert store.delete_run("r1") is False
    assert store.delete_run("missing") is False


def test_count_runs_by_status():
    store = RunStore()
    assert store.count_runs_by_status() == {}
    store.create_run("r1", "a")
    store.create_run("r2", "b")
    store.create_run("r3", "c")
    store.update_run_status("r2", "completed")
    store.update_run_status("r3", "completed")
    assert store.count_runs_by_status() == {"running": 1, "completed": 2}


def test_count_runs():
    store = RunStore()
    assert store.count_runs() == 0
    store.create_run("r1", "a")
    store.create_run("r2", "b")
    assert store.count_runs() == 2
    store.update_run_status("r2", "completed")
    assert store.count_runs() == 2
    store.delete_run("r1")
    assert store.count_runs() == 1


def test_has_run():
    store = RunStore()
    assert store.has_run("missing") is False
    store.create_run("r1", "demo")
    assert store.has_run("r1") is True
    store.delete_run("r1")
    assert store.has_run("r1") is False


def test_list_run_ids_in_creation_order():
    store = RunStore()
    assert store.list_run_ids() == []
    store.create_run("r1", "a")
    store.create_run("r2", "b")
    store.create_run("r3", "c")
    store.update_run_status("r2", "completed")
    assert store.list_run_ids() == ["r1", "r2", "r3"]
    assert store.list_run_ids("completed") == ["r2"]
    assert store.list_run_ids("missing-status") == []
    store.delete_run("r1")
    assert store.list_run_ids() == ["r2", "r3"]


def test_has_checkpoint():
    store = RunStore()
    assert store.has_checkpoint("r1") is False
    store.create_run("r1", "demo")
    assert store.has_checkpoint("r1") is False
    store.save_checkpoint("r1", 1, {"x": 1})
    assert store.has_checkpoint("r1") is True
    store.delete_run("r1")
    assert store.has_checkpoint("r1") is False


def test_delete_checkpoint():
    store = RunStore()
    store.create_run("r1", "demo")
    assert store.delete_checkpoint("r1") is False
    store.save_checkpoint("r1", 2, {"x": 2})
    assert store.delete_checkpoint("r1") is True
    assert store.has_checkpoint("r1") is False
    assert store.load_checkpoint("r1") is None
    # The run itself survives, and a second delete reports False.
    assert store.get_run("r1") is not None
    assert store.delete_checkpoint("r1") is False


def test_count_checkpoints():
    store = RunStore()
    assert store.count_checkpoints() == 0
    store.create_run("r1", "a")
    store.create_run("r2", "b")
    store.save_checkpoint("r1", 1, {"x": 1})
    assert store.count_checkpoints() == 1
    # Saving again for the same run replaces, it does not add.
    store.save_checkpoint("r1", 2, {"x": 2})
    assert store.count_checkpoints() == 1
    store.save_checkpoint("r2", 1, {"y": 1})
    assert store.count_checkpoints() == 2
    store.delete_checkpoint("r1")
    assert store.count_checkpoints() == 1
    store.delete_run("r2")
    assert store.count_checkpoints() == 0


def test_list_checkpoint_run_ids_sorted():
    store = RunStore()
    assert store.list_checkpoint_run_ids() == []
    store.create_run("r2", "b")
    store.create_run("r1", "a")
    store.create_run("r3", "c")
    store.save_checkpoint("r2", 1, {"x": 1})
    store.save_checkpoint("r1", 1, {"y": 1})
    assert store.list_checkpoint_run_ids() == ["r1", "r2"]
    store.delete_checkpoint("r1")
    assert store.list_checkpoint_run_ids() == ["r2"]
    store.delete_run("r2")
    assert store.list_checkpoint_run_ids() == []


def test_checkpoint_step_reports_saved_step():
    store = RunStore()
    assert store.checkpoint_step("r1") is None
    store.create_run("r1", "demo")
    assert store.checkpoint_step("r1") is None
    store.save_checkpoint("r1", 4, {"x": 1})
    assert store.checkpoint_step("r1") == 4
    # Saving again replaces the step, and deleting clears it.
    store.save_checkpoint("r1", 7, {"x": 2})
    assert store.checkpoint_step("r1") == 7
    store.delete_checkpoint("r1")
    assert store.checkpoint_step("r1") is None


def test_has_events_tracks_stored_events():
    store = RunStore()
    assert store.has_events("r1") is False
    store.create_run("r1", "w")
    assert store.has_events("r1") is False
    store.append_event(Event(seq=0, run_id="r1", type="workflow_started",
                             payload={}, ts=1.0))
    assert store.has_events("r1") is True
    assert store.has_events("other") is False


def test_latest_event_type_reports_most_recent_event():
    store = RunStore()
    assert store.latest_event_type("r1") is None
    store.create_run("r1", "w")
    assert store.latest_event_type("r1") is None
    store.append_event(Event(seq=0, run_id="r1", type="workflow_started",
                             payload={}, ts=1.0))
    assert store.latest_event_type("r1") == "workflow_started"
    store.append_event(Event(seq=1, run_id="r1", type="step_completed",
                             payload={}, ts=2.0))
    assert store.latest_event_type("r1") == "step_completed"
    assert store.latest_event_type("other") is None


def test_count_events_by_type_groups_stored_events():
    store = RunStore()
    assert store.count_events_by_type("r1") == {}
    store.create_run("r1", "w")
    assert store.count_events_by_type("r1") == {}
    store.append_event(Event(seq=0, run_id="r1", type="workflow_started",
                             payload={}, ts=1.0))
    store.append_event(Event(seq=1, run_id="r1", type="step_completed",
                             payload={}, ts=2.0))
    store.append_event(Event(seq=2, run_id="r1", type="step_completed",
                             payload={}, ts=3.0))
    assert store.count_events_by_type("r1") == {
        "workflow_started": 1,
        "step_completed": 2,
    }
    assert store.count_events_by_type("other") == {}


def test_distinct_event_types_are_sorted_and_deduplicated():
    store = RunStore()
    assert store.distinct_event_types("r1") == []
    store.create_run("r1", "w")
    assert store.distinct_event_types("r1") == []
    store.append_event(Event(seq=0, run_id="r1", type="step_completed",
                             payload={}, ts=1.0))
    store.append_event(Event(seq=1, run_id="r1", type="workflow_started",
                             payload={}, ts=2.0))
    store.append_event(Event(seq=2, run_id="r1", type="step_completed",
                             payload={}, ts=3.0))
    assert store.distinct_event_types("r1") == [
        "step_completed",
        "workflow_started",
    ]
    assert store.distinct_event_types("other") == []


def test_first_event_type_reports_earliest_event():
    store = RunStore()
    assert store.first_event_type("r1") is None
    store.create_run("r1", "w")
    assert store.first_event_type("r1") is None
    store.append_event(Event(seq=0, run_id="r1", type="workflow_started",
                             payload={}, ts=1.0))
    assert store.first_event_type("r1") == "workflow_started"
    store.append_event(Event(seq=1, run_id="r1", type="step_completed",
                             payload={}, ts=2.0))
    assert store.first_event_type("r1") == "workflow_started"
    assert store.first_event_type("other") is None


def test_count_all_events_sums_across_runs():
    store = RunStore()
    assert store.count_all_events() == 0
    store.create_run("r1", "w")
    store.create_run("r2", "w")
    assert store.count_all_events() == 0
    store.append_event(Event(seq=0, run_id="r1", type="workflow_started",
                             payload={}, ts=1.0))
    store.append_event(Event(seq=1, run_id="r1", type="step_completed",
                             payload={}, ts=2.0))
    store.append_event(Event(seq=0, run_id="r2", type="workflow_started",
                             payload={}, ts=1.0))
    assert store.count_all_events() == 3
    store.delete_run("r1")
    assert store.count_all_events() == 1


def test_list_pending_run_ids_tracks_unresolved_runs():
    store = RunStore()
    assert store.list_pending_run_ids() == []
    store.create_run("r2", "w")
    store.create_run("r1", "w")
    assert store.list_pending_run_ids() == []
    a1 = store.save_approval("r2", "step_a", "ok?")
    store.save_approval("r1", "step_b", "ok?")
    store.save_approval("r2", "step_c", "ok?")
    assert store.list_pending_run_ids() == ["r1", "r2"]
    store.resolve_approval(a1, {"approved": True})
    assert store.list_pending_run_ids() == ["r1", "r2"]
    # r2 still has one pending approval left; resolving r1's only
    # approval drops r1 from the list.
    pending_r1 = store.pending_approvals("r1")
    store.resolve_approval(pending_r1[0]["id"], {"approved": True})
    assert store.list_pending_run_ids() == ["r2"]
    assert store.list_pending_run_ids() != ["other"]


def test_latest_run_id_reports_most_recent_run():
    store = RunStore()
    try:
        assert store.latest_run_id() is None
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.update_run_status("r2", "completed")
        assert store.latest_run_id() == "r2"
        assert store.latest_run_id(status="completed") == "r2"
        assert store.latest_run_id(status="failed") is None
    finally:
        store.close()


def test_oldest_run_id_reports_earliest_run():
    store = RunStore()
    try:
        assert store.oldest_run_id() is None
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.update_run_status("r2", "completed")
        assert store.oldest_run_id() == "r1"
        assert store.oldest_run_id(status="completed") == "r2"
        assert store.oldest_run_id(status="failed") is None
    finally:
        store.close()


def test_count_resolved_approvals_tracks_decisions():
    store = RunStore()
    try:
        assert store.count_resolved_approvals() == 0
        store.create_run("r1", "first")
        a1 = store.save_approval("r1", "step", "Ship it?")
        store.save_approval("r1", "step2", "Deploy?")
        assert store.count_resolved_approvals() == 0
        assert store.count_resolved_approvals("r1") == 0
        store.resolve_approval(a1, "approved")
        assert store.count_resolved_approvals() == 1
        assert store.count_resolved_approvals("r1") == 1
        assert store.count_resolved_approvals("other") == 0
    finally:
        store.close()


def test_count_runs_with_status_counts_one_status():
    store = RunStore()
    try:
        assert store.count_runs_with_status("running") == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.update_run_status("r2", "completed")
        assert store.count_runs_with_status("completed") == 1
        assert store.count_runs_with_status("running") == 1
        assert store.count_runs_with_status("failed") == 0
    finally:
        store.close()

def test_list_resolved_run_ids_returns_sorted_distinct_runs():
    store = RunStore()
    try:
        assert store.list_resolved_run_ids() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        a2 = store.save_approval("r2", "step_a", "ok?")
        store.save_approval("r1", "step_b", "ok?")
        a2b = store.save_approval("r2", "step_c", "ok?")
        assert store.list_resolved_run_ids() == []
        store.resolve_approval(a2, "approved")
        store.resolve_approval(a2b, "rejected")
        assert store.list_resolved_run_ids() == ["r2"]
    finally:
        store.close()


def test_has_run_with_status_reflects_any_match():
    store = RunStore()
    try:
        assert store.has_run_with_status("running") is False
        store.create_run("r1", "first")
        assert store.has_run_with_status("running") is True
        assert store.has_run_with_status("failed") is False
        store.update_run_status("r1", "failed")
        assert store.has_run_with_status("failed") is True
        assert store.has_run_with_status("running") is False
    finally:
        store.close()


def test_has_pending_approval_reflects_waiting_review():
    store = RunStore()
    try:
        assert store.has_pending_approval() is False
        store.create_run("r1", "first")
        approval_id = store.save_approval("r1", "step", "Ship it?")
        assert store.has_pending_approval() is True
        assert store.has_pending_approval("r1") is True
        assert store.has_pending_approval("other") is False
        store.resolve_approval(approval_id, "approved")
        assert store.has_pending_approval() is False
        assert store.has_pending_approval("r1") is False
    finally:
        store.close()


def test_has_resolved_approval_reflects_finished_review():
    store = RunStore()
    try:
        assert store.has_resolved_approval() is False
        store.create_run("r1", "first")
        approval_id = store.save_approval("r1", "step", "Ship it?")
        assert store.has_resolved_approval() is False
        assert store.has_resolved_approval("r1") is False
        store.resolve_approval(approval_id, "approved")
        assert store.has_resolved_approval() is True
        assert store.has_resolved_approval("r1") is True
        assert store.has_resolved_approval("other") is False
    finally:
        store.close()


def test_list_pending_approval_ids_tracks_waiting_review():
    store = RunStore()
    try:
        assert store.list_pending_approval_ids() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        first = store.save_approval("r1", "step", "Ship it?")
        second = store.save_approval("r2", "step", "Ship it?")
        assert store.list_pending_approval_ids() == [first, second]
        assert store.list_pending_approval_ids("r2") == [second]
        store.resolve_approval(first, "approved")
        assert store.list_pending_approval_ids() == [second]
    finally:
        store.close()


def test_list_resolved_approval_ids_tracks_finished_review():
    store = RunStore()
    try:
        assert store.list_resolved_approval_ids() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        first = store.save_approval("r1", "step", "Ship it?")
        second = store.save_approval("r2", "step", "Ship it?")
        assert store.list_resolved_approval_ids() == []
        store.resolve_approval(second, "rejected")
        assert store.list_resolved_approval_ids() == [second]
        assert store.list_resolved_approval_ids("r1") == []
        store.resolve_approval(first, "approved")
        assert store.list_resolved_approval_ids() == [first, second]
        assert store.list_resolved_approval_ids("r2") == [second]
    finally:
        store.close()

def test_count_approvals_totals_pending_and_resolved():
    store = RunStore()
    try:
        assert store.count_approvals() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        first = store.save_approval("r1", "step", "Ship it?")
        store.save_approval("r2", "step", "Ship it?")
        assert store.count_approvals() == 2
        assert store.count_approvals("r1") == 1
        assert store.count_approvals("other") == 0
        store.resolve_approval(first, "approved")
        assert store.count_approvals() == 2
        assert store.count_approvals("r1") == 1
    finally:
        store.close()

def test_list_approval_ids_covers_pending_and_resolved():
    store = RunStore()
    try:
        assert store.list_approval_ids() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        first = store.save_approval("r1", "step", "Ship it?")
        second = store.save_approval("r2", "step", "Ship it?")
        assert store.list_approval_ids() == [first, second]
        assert store.list_approval_ids("r1") == [first]
        assert store.list_approval_ids("other") == []
        store.resolve_approval(first, "approved")
        assert store.list_approval_ids() == [first, second]
        assert store.list_approval_ids("r2") == [second]
    finally:
        store.close()


def test_list_approval_run_ids_covers_pending_and_resolved():
    store = RunStore()
    try:
        assert store.list_approval_run_ids() == []
        store.create_run("r2", "second")
        store.create_run("r1", "first")
        store.create_run("r3", "third")
        first = store.save_approval("r2", "step", "Ship it?")
        store.save_approval("r1", "step", "Ship it?")
        assert store.list_approval_run_ids() == ["r1", "r2"]
        store.resolve_approval(first, "approved")
        assert store.list_approval_run_ids() == ["r1", "r2"]
    finally:
        store.close()


def test_count_approval_runs_counts_distinct_runs():
    store = RunStore()
    try:
        assert store.count_approval_runs() == 0
        store.create_run("r2", "second")
        store.create_run("r1", "first")
        first = store.save_approval("r2", "step", "Ship it?")
        store.save_approval("r2", "step", "Ship it too?")
        store.save_approval("r1", "step", "Ship it?")
        assert store.count_approval_runs() == 2
        store.resolve_approval(first, "approved")
        assert store.count_approval_runs() == 2
    finally:
        store.close()


def test_share_approval_runs_measures_reviewed_fraction():
    store = RunStore()
    try:
        assert store.share_approval_runs() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        store.save_approval("r2", "step", "Ship it?")
        assert store.share_approval_runs() == 0.25
        store.save_approval("r2", "step", "Ship it too?")
        assert store.share_approval_runs() == 0.25
        store.save_approval("r1", "step", "Ship it?")
        assert store.share_approval_runs() == 0.5
    finally:
        store.close()


def test_count_runs_without_approval_counts_untouched_runs():
    store = RunStore()
    try:
        assert store.count_runs_without_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.count_runs_without_approval() == 3
        store.save_approval("r2", "step", "Ship it?")
        assert store.count_runs_without_approval() == 2
        store.save_approval("r2", "step", "Ship it too?")
        assert store.count_runs_without_approval() == 2
    finally:
        store.close()


def test_share_runs_without_approval_measures_untouched_fraction():
    store = RunStore()
    try:
        assert store.share_runs_without_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        assert store.share_runs_without_approval() == 1.0
        store.save_approval("r2", "step", "Ship it?")
        assert store.share_runs_without_approval() == 0.75
        store.save_approval("r2", "step", "Ship it too?")
        assert store.share_runs_without_approval() == 0.75
        store.save_approval("r1", "step", "Ship it?")
        assert store.share_runs_without_approval() == 0.5
    finally:
        store.close()


def test_count_runs_with_pending_approval_counts_waiting_runs():
    store = RunStore()
    try:
        assert store.count_runs_with_pending_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.count_runs_with_pending_approval() == 0
        first = store.save_approval("r2", "step", "Ship it?")
        assert store.count_runs_with_pending_approval() == 1
        store.save_approval("r2", "step", "Ship it too?")
        assert store.count_runs_with_pending_approval() == 1
        store.save_approval("r1", "step", "Ship it?")
        assert store.count_runs_with_pending_approval() == 2
        store.resolve_approval(first, "approved")
        assert store.count_runs_with_pending_approval() == 2
    finally:
        store.close()


def test_share_runs_with_pending_approval_measures_waiting_fraction():
    store = RunStore()
    try:
        assert store.share_runs_with_pending_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        assert store.share_runs_with_pending_approval() == 0.0
        first = store.save_approval("r2", "step", "Ship it?")
        assert store.share_runs_with_pending_approval() == 0.25
        store.save_approval("r2", "step", "Ship it too?")
        assert store.share_runs_with_pending_approval() == 0.25
        store.save_approval("r1", "step", "Ship it?")
        assert store.share_runs_with_pending_approval() == 0.5
        store.resolve_approval(first, "approved")
        assert store.share_runs_with_pending_approval() == 0.5
    finally:
        store.close()

def test_count_runs_with_resolved_approval_counts_decided_runs():
    store = RunStore()
    try:
        assert store.count_runs_with_resolved_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        first = store.save_approval("r2", "step", "Ship it?")
        assert store.count_runs_with_resolved_approval() == 0
        store.resolve_approval(first, "approved")
        assert store.count_runs_with_resolved_approval() == 1
        second = store.save_approval("r2", "step", "Ship it too?")
        store.resolve_approval(second, "approved")
        assert store.count_runs_with_resolved_approval() == 1
        third = store.save_approval("r1", "step", "Ship it?")
        store.resolve_approval(third, "rejected")
        assert store.count_runs_with_resolved_approval() == 2
    finally:
        store.close()

def test_share_runs_with_resolved_approval_measures_decided_fraction():
    store = RunStore()
    try:
        assert store.share_runs_with_resolved_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        assert store.share_runs_with_resolved_approval() == 0.0
        first = store.save_approval("r2", "step", "Ship it?")
        assert store.share_runs_with_resolved_approval() == 0.0
        store.resolve_approval(first, "approved")
        assert store.share_runs_with_resolved_approval() == 0.25
        second = store.save_approval("r2", "step", "Ship it too?")
        store.resolve_approval(second, "approved")
        assert store.share_runs_with_resolved_approval() == 0.25
        third = store.save_approval("r1", "step", "Ship it?")
        store.resolve_approval(third, "rejected")
        assert store.share_runs_with_resolved_approval() == 0.5
    finally:
        store.close()


def test_share_runs_with_checkpoint_measures_resumable_fraction():
    store = RunStore()
    try:
        assert store.share_runs_with_checkpoint() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        assert store.share_runs_with_checkpoint() == 0.0
        store.save_checkpoint("r2", 3, {"step": 3})
        assert store.share_runs_with_checkpoint() == 0.25
        store.save_checkpoint("r2", 4, {"step": 4})
        assert store.share_runs_with_checkpoint() == 0.25
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.share_runs_with_checkpoint() == 0.5
        store.delete_checkpoint("r1")
        assert store.share_runs_with_checkpoint() == 0.25
    finally:
        store.close()


def test_count_runs_with_checkpoint_counts_resumable_runs():
    store = RunStore()
    try:
        assert store.count_runs_with_checkpoint() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.count_runs_with_checkpoint() == 0
        store.save_checkpoint("r2", 3, {"step": 3})
        assert store.count_runs_with_checkpoint() == 1
        store.save_checkpoint("r2", 4, {"step": 4})
        assert store.count_runs_with_checkpoint() == 1
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.count_runs_with_checkpoint() == 2
        store.delete_checkpoint("r1")
        assert store.count_runs_with_checkpoint() == 1
    finally:
        store.close()


def test_count_runs_without_checkpoint_counts_unresumable_runs():
    store = RunStore()
    try:
        assert store.count_runs_without_checkpoint() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.count_runs_without_checkpoint() == 2
        store.save_checkpoint("r2", 3, {"step": 3})
        assert store.count_runs_without_checkpoint() == 1
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.count_runs_without_checkpoint() == 0
        store.delete_checkpoint("r1")
        assert store.count_runs_without_checkpoint() == 1
    finally:
        store.close()


def test_share_runs_without_checkpoint_measures_unresumable_fraction():
    store = RunStore()
    try:
        assert store.share_runs_without_checkpoint() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        assert store.share_runs_without_checkpoint() == 1.0
        store.save_checkpoint("r2", 3, {"step": 3})
        assert store.share_runs_without_checkpoint() == 0.75
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.share_runs_without_checkpoint() == 0.5
        store.delete_checkpoint("r1")
        assert store.share_runs_without_checkpoint() == 0.75
    finally:
        store.close()


def test_list_runs_without_checkpoint_lists_unresumable_runs():
    store = RunStore()
    try:
        assert store.list_runs_without_checkpoint() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_without_checkpoint() == ["r1", "r2", "r3"]
        store.save_checkpoint("r2", 3, {"step": 3})
        assert store.list_runs_without_checkpoint() == ["r1", "r3"]
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.list_runs_without_checkpoint() == ["r3"]
        store.delete_checkpoint("r2")
        assert store.list_runs_without_checkpoint() == ["r2", "r3"]
    finally:
        store.close()


def test_list_runs_with_checkpoint_lists_resumable_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_checkpoint() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_with_checkpoint() == []
        store.save_checkpoint("r2", 3, {"step": 3})
        assert store.list_runs_with_checkpoint() == ["r2"]
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.list_runs_with_checkpoint() == ["r1", "r2"]
        store.delete_checkpoint("r2")
        assert store.list_runs_with_checkpoint() == ["r1"]
    finally:
        store.close()



def test_list_runs_without_approval_lists_untouched_runs():
    store = RunStore()
    try:
        assert store.list_runs_without_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_without_approval() == ["r1", "r2", "r3"]
        store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_without_approval() == ["r1", "r3"]
        store.save_approval("r1", "gate", "Ship it?")
        assert store.list_runs_without_approval() == ["r3"]
    finally:
        store.close()


def test_list_runs_with_approval_lists_reviewed_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_with_approval() == []
        store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_with_approval() == ["r2"]
        store.save_approval("r1", "gate", "Ship it?")
        assert store.list_runs_with_approval() == ["r1", "r2"]
    finally:
        store.close()


def test_list_runs_with_pending_approval_lists_waiting_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_pending_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_with_pending_approval() == []
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_with_pending_approval() == ["r2"]
        store.save_approval("r1", "gate", "Ship it?")
        assert store.list_runs_with_pending_approval() == ["r1", "r2"]
        store.resolve_approval(aid, "approved")
        assert store.list_runs_with_pending_approval() == ["r1"]
    finally:
        store.close()


def test_list_runs_with_resolved_approval_lists_decided_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_resolved_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_with_resolved_approval() == []
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_with_resolved_approval() == []
        store.resolve_approval(aid, "approved")
        assert store.list_runs_with_resolved_approval() == ["r2"]
        aid1 = store.save_approval("r1", "gate", "Ship it?")
        store.resolve_approval(aid1, "rejected")
        assert store.list_runs_with_resolved_approval() == ["r1", "r2"]
    finally:
        store.close()


def test_list_runs_without_resolved_approval_lists_undecided_runs():
    store = RunStore()
    try:
        assert store.list_runs_without_resolved_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_without_resolved_approval() == ["r1", "r2", "r3"]
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_without_resolved_approval() == ["r1", "r2", "r3"]
        store.resolve_approval(aid, "approved")
        assert store.list_runs_without_resolved_approval() == ["r1", "r3"]
    finally:
        store.close()


def test_list_runs_without_pending_approval_lists_unblocked_runs():
    store = RunStore()
    try:
        assert store.list_runs_without_pending_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_without_pending_approval() == ["r1", "r2", "r3"]
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_without_pending_approval() == ["r1", "r3"]
        store.resolve_approval(aid, "approved")
        assert store.list_runs_without_pending_approval() == ["r1", "r2", "r3"]
    finally:
        store.close()


def test_list_runs_with_checkpoint_and_approval_lists_resumable_reviewed_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_checkpoint_and_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_checkpoint("r2", 1, {"step": 1})
        store.save_approval("r2", "gate", "Ship it?")
        store.save_approval("r3", "gate", "Ship it?")
        assert store.list_runs_with_checkpoint_and_approval() == ["r2"]
    finally:
        store.close()

def test_list_runs_with_checkpoint_without_approval_lists_unreviewed_resumable_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_checkpoint_without_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_checkpoint("r2", 1, {"step": 1})
        store.save_approval("r2", "gate", "Ship it?")
        store.save_approval("r3", "gate", "Ship it?")
        assert store.list_runs_with_checkpoint_without_approval() == ["r1"]
    finally:
        store.close()


def test_list_runs_with_approval_without_checkpoint_lists_reviewed_unresumable_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_approval_without_checkpoint() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_checkpoint("r2", 1, {"step": 1})
        store.save_approval("r2", "gate", "Ship it?")
        store.save_approval("r3", "gate", "Ship it?")
        assert store.list_runs_with_approval_without_checkpoint() == ["r3"]
    finally:
        store.close()


def test_list_runs_without_checkpoint_or_approval_lists_untouched_runs():
    store = RunStore()
    try:
        assert store.list_runs_without_checkpoint_or_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_checkpoint("r2", 1, {"step": 1})
        store.save_approval("r2", "gate", "Ship it?")
        store.save_approval("r3", "gate", "Ship it?")
        assert store.list_runs_without_checkpoint_or_approval() == ["r4"]
    finally:
        store.close()


def test_count_runs_without_checkpoint_or_approval_counts_untouched_runs():
    store = RunStore()
    try:
        assert store.count_runs_without_checkpoint_or_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_approval("r3", "gate", "Ship it?")
        assert store.count_runs_without_checkpoint_or_approval() == 2
    finally:
        store.close()


def test_count_runs_with_checkpoint_and_approval_counts_fully_instrumented_runs():
    store = RunStore()
    try:
        assert store.count_runs_with_checkpoint_and_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_approval("r1", "gate", "Ship it?")
        store.save_checkpoint("r2", 1, {"step": 1})
        assert store.count_runs_with_checkpoint_and_approval() == 1
    finally:
        store.close()


def test_count_runs_with_approval_without_checkpoint_counts_gated_unrecorded_runs():
    store = RunStore()
    try:
        assert store.count_runs_with_approval_without_checkpoint() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.save_approval("r1", "gate", "Ship it?")
        store.save_approval("r2", "gate", "Ship it?")
        store.save_checkpoint("r2", 1, {"step": 1})
        assert store.count_runs_with_approval_without_checkpoint() == 1
    finally:
        store.close()


def test_count_runs_with_checkpoint_without_approval_counts_resumable_unreviewed_runs():
    store = RunStore()
    try:
        assert store.count_runs_with_checkpoint_without_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_checkpoint("r2", 1, {"step": 1})
        store.save_approval("r2", "gate", "Ship it?")
        assert store.count_runs_with_checkpoint_without_approval() == 1
    finally:
        store.close()


def test_share_runs_without_checkpoint_or_approval_shows_untouched_fraction():
    store = RunStore()
    try:
        assert store.share_runs_without_checkpoint_or_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_approval("r3", "gate", "Ship it?")
        assert store.share_runs_without_checkpoint_or_approval() == 0.5
    finally:
        store.close()


def test_share_runs_with_checkpoint_and_approval_shows_fully_instrumented_fraction():
    store = RunStore()
    try:
        assert store.share_runs_with_checkpoint_and_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_approval("r1", "gate", "Ship it?")
        store.save_checkpoint("r2", 1, {"step": 1})
        assert store.share_runs_with_checkpoint_and_approval() == 0.5
    finally:
        store.close()


def test_share_runs_with_checkpoint_without_approval_shows_resumable_ungated_fraction():
    store = RunStore()
    try:
        assert store.share_runs_with_checkpoint_without_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_checkpoint("r2", 1, {"step": 1})
        store.save_approval("r2", "gate", "Ship it?")
        assert store.share_runs_with_checkpoint_without_approval() == 0.5
    finally:
        store.close()


def test_share_runs_with_approval_without_checkpoint_shows_gated_unresumable_fraction():
    store = RunStore()
    try:
        assert store.share_runs_with_approval_without_checkpoint() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.save_approval("r1", "gate", "Ship it?")
        store.save_checkpoint("r2", 1, {"step": 1})
        store.save_approval("r2", "gate", "Ship it?")
        assert store.share_runs_with_approval_without_checkpoint() == 0.5
    finally:
        store.close()


def test_list_runs_with_checkpoint_or_approval_unions_safeguarded_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_checkpoint_or_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_approval("r3", "gate", "Ship it?")
        store.save_checkpoint("r4", 1, {"step": 1})
        store.save_approval("r4", "gate", "Ship it?")
        assert store.list_runs_with_checkpoint_or_approval() == ["r1", "r3", "r4"]
        assert store.count_runs_with_checkpoint_or_approval() == 3
    finally:
        store.close()


def test_share_runs_with_checkpoint_or_approval_shows_safeguarded_fraction():
    store = RunStore()
    try:
        assert store.share_runs_with_checkpoint_or_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        store.create_run("r4", "fourth")
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_approval("r3", "gate", "Ship it?")
        assert store.share_runs_with_checkpoint_or_approval() == 0.5
    finally:
        store.close()


def test_has_run_with_checkpoint_or_approval_flags_safeguarded_runs():
    store = RunStore()
    try:
        assert store.has_run_with_checkpoint_or_approval() is False
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.has_run_with_checkpoint_or_approval() is False
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.has_run_with_checkpoint_or_approval() is True
    finally:
        store.close()


def test_has_run_without_checkpoint_or_approval_flags_untouched_runs():
    store = RunStore()
    try:
        assert store.has_run_without_checkpoint_or_approval() is False
        store.create_run("r1", "first")
        assert store.has_run_without_checkpoint_or_approval() is True
        store.save_checkpoint("r1", 1, {"step": 1})
        store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_without_checkpoint_or_approval() is False
    finally:
        store.close()


def test_has_run_with_checkpoint_and_approval_flags_fully_safeguarded_runs():
    store = RunStore()
    try:
        assert store.has_run_with_checkpoint_and_approval() is False
        store.create_run("r1", "first")
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.has_run_with_checkpoint_and_approval() is False
        store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_with_checkpoint_and_approval() is True
    finally:
        store.close()


def test_has_run_with_approval_without_checkpoint_flags_gated_uncheckpointed_runs():
    store = RunStore()
    try:
        assert store.has_run_with_approval_without_checkpoint() is False
        store.create_run("r1", "first")
        store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_with_approval_without_checkpoint() is True
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.has_run_with_approval_without_checkpoint() is False
    finally:
        store.close()


def test_has_run_with_checkpoint_without_approval_flags_checkpointed_ungated_runs():
    store = RunStore()
    try:
        assert store.has_run_with_checkpoint_without_approval() is False
        store.create_run("r1", "first")
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.has_run_with_checkpoint_without_approval() is True
        store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_with_checkpoint_without_approval() is False
    finally:
        store.close()


def test_has_run_with_checkpoint_flags_checkpointed_runs():
    store = RunStore()
    try:
        assert store.has_run_with_checkpoint() is False
        store.create_run("r1", "first")
        assert store.has_run_with_checkpoint() is False
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.has_run_with_checkpoint() is True
    finally:
        store.close()


def test_has_run_with_approval_flags_gated_runs():
    store = RunStore()
    try:
        assert store.has_run_with_approval() is False
        store.create_run("r1", "first")
        assert store.has_run_with_approval() is False
        store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_with_approval() is True
    finally:
        store.close()


def test_has_run_without_checkpoint_flags_uncheckpointed_runs():
    store = RunStore()
    try:
        assert store.has_run_without_checkpoint() is False
        store.create_run("r1", "first")
        assert store.has_run_without_checkpoint() is True
        store.save_checkpoint("r1", 1, {"step": 1})
        assert store.has_run_without_checkpoint() is False
    finally:
        store.close()


def test_has_run_without_approval_flags_ungated_runs():
    store = RunStore()
    try:
        assert store.has_run_without_approval() is False
        store.create_run("r1", "first")
        assert store.has_run_without_approval() is True
        store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_without_approval() is False
    finally:
        store.close()


def test_has_run_with_pending_approval_flags_waiting_runs():
    store = RunStore()
    try:
        assert store.has_run_with_pending_approval() is False
        store.create_run("r1", "first")
        assert store.has_run_with_pending_approval() is False
        aid = store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_with_pending_approval() is True
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.has_run_with_pending_approval() is False
    finally:
        store.close()


def test_has_run_with_resolved_approval_flags_decided_runs():
    store = RunStore()
    try:
        assert store.has_run_with_resolved_approval() is False
        store.create_run("r1", "first")
        aid = store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_with_resolved_approval() is False
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.has_run_with_resolved_approval() is True
    finally:
        store.close()


def test_has_run_without_pending_approval_flags_settled_runs():
    store = RunStore()
    try:
        assert store.has_run_without_pending_approval() is False
        store.create_run("r1", "first")
        assert store.has_run_without_pending_approval() is True
        aid = store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_without_pending_approval() is False
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.has_run_without_pending_approval() is True
    finally:
        store.close()


def test_has_run_without_resolved_approval_flags_undecided_runs():
    store = RunStore()
    try:
        assert store.has_run_without_resolved_approval() is False
        store.create_run("r1", "first")
        assert store.has_run_without_resolved_approval() is True
        aid = store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_without_resolved_approval() is True
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.has_run_without_resolved_approval() is False
    finally:
        store.close()


def test_share_runs_without_pending_approval_tracks_settled_runs():
    store = RunStore()
    try:
        assert store.share_runs_without_pending_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.share_runs_without_pending_approval() == 1.0
        aid = store.save_approval("r1", "gate", "Ship it?")
        assert store.share_runs_without_pending_approval() == 0.5
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.share_runs_without_pending_approval() == 1.0
    finally:
        store.close()


def test_share_runs_without_resolved_approval_tracks_undecided_runs():
    store = RunStore()
    try:
        assert store.share_runs_without_resolved_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.share_runs_without_resolved_approval() == 1.0
        aid = store.save_approval("r1", "gate", "Ship it?")
        assert store.share_runs_without_resolved_approval() == 1.0
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.share_runs_without_resolved_approval() == 0.5
    finally:
        store.close()


def test_share_runs_with_status_tracks_one_status():
    store = RunStore()
    try:
        assert store.share_runs_with_status("running") == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.share_runs_with_status("running") == 1.0
        store.update_run_status("r1", "failed")
        assert store.share_runs_with_status("running") == 0.5
        assert store.share_runs_with_status("failed") == 0.5
        assert store.share_runs_with_status("done") == 0.0
    finally:
        store.close()


def test_list_runs_with_pending_or_resolved_approval_collects_gated_runs():
    store = RunStore()
    try:
        assert store.list_runs_with_pending_or_resolved_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_with_pending_or_resolved_approval() == []
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_with_pending_or_resolved_approval() == ["r2"]
        store.save_approval("r3", "gate", "Ship it?")
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.list_runs_with_pending_or_resolved_approval() == ["r2", "r3"]
    finally:
        store.close()


def test_count_runs_with_pending_or_resolved_approval_tallies_gated_runs():
    store = RunStore()
    try:
        assert store.count_runs_with_pending_or_resolved_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.count_runs_with_pending_or_resolved_approval() == 0
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.count_runs_with_pending_or_resolved_approval() == 1
        store.save_approval("r3", "gate", "Ship it?")
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.count_runs_with_pending_or_resolved_approval() == 2
    finally:
        store.close()


def test_share_runs_with_pending_or_resolved_approval_tracks_gated_share():
    store = RunStore()
    try:
        assert store.share_runs_with_pending_or_resolved_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.share_runs_with_pending_or_resolved_approval() == 0.0
        aid = store.save_approval("r1", "gate", "Ship it?")
        assert store.share_runs_with_pending_or_resolved_approval() == 0.5
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.share_runs_with_pending_or_resolved_approval() == 0.5
    finally:
        store.close()


def test_has_run_with_pending_or_resolved_approval_flags_gated_runs():
    store = RunStore()
    try:
        assert store.has_run_with_pending_or_resolved_approval() is False
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.has_run_with_pending_or_resolved_approval() is False
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.has_run_with_pending_or_resolved_approval() is True
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.has_run_with_pending_or_resolved_approval() is True
    finally:
        store.close()


def test_list_runs_without_pending_or_resolved_approval_lists_ungated_runs():
    store = RunStore()
    try:
        assert store.list_runs_without_pending_or_resolved_approval() == []
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.list_runs_without_pending_or_resolved_approval() == ["r1", "r2", "r3"]
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.list_runs_without_pending_or_resolved_approval() == ["r1", "r3"]
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.list_runs_without_pending_or_resolved_approval() == ["r1", "r3"]
    finally:
        store.close()


def test_count_runs_without_pending_or_resolved_approval_tallies_ungated_runs():
    store = RunStore()
    try:
        assert store.count_runs_without_pending_or_resolved_approval() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.count_runs_without_pending_or_resolved_approval() == 3
        aid = store.save_approval("r2", "gate", "Ship it?")
        assert store.count_runs_without_pending_or_resolved_approval() == 2
        store.resolve_approval(aid, {"verdict": "approve"})
        assert store.count_runs_without_pending_or_resolved_approval() == 2
    finally:
        store.close()


def test_share_runs_without_pending_or_resolved_approval_tracks_ungated_share():
    store = RunStore()
    try:
        assert store.share_runs_without_pending_or_resolved_approval() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.share_runs_without_pending_or_resolved_approval() == 1.0
        store.save_approval("r1", "gate", "Ship it?")
        assert store.share_runs_without_pending_or_resolved_approval() == 0.5
    finally:
        store.close()


def test_has_run_without_pending_or_resolved_approval_flags_ungated_runs():
    store = RunStore()
    try:
        assert store.has_run_without_pending_or_resolved_approval() is False
        store.create_run("r1", "first")
        assert store.has_run_without_pending_or_resolved_approval() is True
        store.save_approval("r1", "gate", "Ship it?")
        assert store.has_run_without_pending_or_resolved_approval() is False
    finally:
        store.close()


def test_average_events_per_run_divides_events_across_runs():
    store = RunStore()
    try:
        assert store.average_events_per_run() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.average_events_per_run() == 0.0
        store.append_event(Event(seq=0, run_id="r1", type="started",
                                 payload={}, ts=1.0))
        store.append_event(Event(seq=1, run_id="r1", type="finished",
                                 payload={}, ts=2.0))
        store.append_event(Event(seq=0, run_id="r2", type="started",
                                 payload={}, ts=3.0))
        store.append_event(Event(seq=1, run_id="r2", type="finished",
                                 payload={}, ts=4.0))
        assert store.average_events_per_run() == 2.0
        store.append_event(Event(seq=2, run_id="r1", type="noted",
                                 payload={}, ts=5.0))
        assert store.average_events_per_run() == 2.5
    finally:
        store.close()



def test_median_events_per_run_reads_the_typical_run():
    store = RunStore()
    try:
        assert store.median_events_per_run() == 0.0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        store.create_run("r3", "third")
        assert store.median_events_per_run() == 0.0
        for i in range(4):
            store.append_event(Event(seq=i, run_id="r1", type="noted",
                                     payload={}, ts=float(i)))
        store.append_event(Event(seq=0, run_id="r2", type="noted",
                                 payload={}, ts=9.0))
        store.append_event(Event(seq=0, run_id="r3", type="noted",
                                 payload={}, ts=10.0))
        store.append_event(Event(seq=1, run_id="r3", type="noted",
                                 payload={}, ts=11.0))
        # event counts are 4, 1, 2; the median is 2
        assert store.median_events_per_run() == 2.0
    finally:
        store.close()


def test_max_events_per_run_finds_the_longest_trace():
    store = RunStore()
    try:
        assert store.max_events_per_run() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.max_events_per_run() == 0
        for i in range(3):
            store.append_event(Event(seq=i, run_id="r1", type="noted",
                                     payload={}, ts=float(i)))
        store.append_event(Event(seq=0, run_id="r2", type="noted",
                                 payload={}, ts=9.0))
        assert store.max_events_per_run() == 3
    finally:
        store.close()

def test_min_events_per_run_finds_the_shortest_trace():
    store = RunStore()
    try:
        assert store.min_events_per_run() == 0
        store.create_run("r1", "first")
        store.create_run("r2", "second")
        assert store.min_events_per_run() == 0
        for i in range(3):
            store.append_event(Event(seq=i, run_id="r1", type="noted",
                                     payload={}, ts=float(i)))
        store.append_event(Event(seq=0, run_id="r2", type="noted",
                                 payload={}, ts=9.0))
        # event counts are 3 and 1; the floor is 1
        assert store.min_events_per_run() == 1
    finally:
        store.close()
