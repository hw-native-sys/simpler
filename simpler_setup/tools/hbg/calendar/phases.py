# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
"""Calendar AICore phase vocabulary."""

PHASES_BY_PRODUCER = {
    "aicore": frozenset(
        [
            "scalar_window",
            "scalar_percounter_resolve",
            "scalar_percounter_probe_fanin",
            "scalar_percounter_load_calendar_binding",
            "scalar_percounter_calendar_execute_range",
            "scalar_percounter_publish_completion",
            "scalar_percounter_step",
            "scalar_percounter_claim",
            "scalar_percounter_own_entry",
            "scalar_percounter_discover_records",
            "scalar_percounter_shared_head",
            "scalar_percounter_service_records",
            "scalar_percounter_entry",
            "scalar_percounter_idle",
            "scalar_percounter_release_mix_publication",
            "scalar_percounter_async_tick",
            "scalar_run_percounter_lane",
            "scalar_percounter_async_seal",
            "scalar_atomic_fetch_add",
            "scalar_atomic_fetch_add_issue",
            "scalar_atomic_cas",
            "scalar_atomic_store_issue",
            "scalar_bypass_load",
            "scalar_dcci_out",
            "scalar_dcci_single",
            "scalar_dcci_entire",
            "scalar_dsb_all",
            "scalar_ssbuf_load",
            "scalar_ssbuf_store",
            "scalar_trace_finish",
            "scalar_trace_finish_clean_entire",
            "scalar_trace_finish_barrier",
            "scalar_bypass_store_issue",
            "scalar_dsb_ddr",
            "scalar_calendar_range_enter",
            "scalar_calendar_range_exit",
            "scalar_calendar_mix_rendezvous",
            "scalar_calendar_output_fence",
            "scalar_soc_sram_read",
            "scalar_soc_sram_add_issue",
            "scalar_soc_sram_or_issue",
            "scalar_percounter_signal_calendar_barrier",
            "scalar_percounter_wait_calendar_barrier",
            "scalar_percounter_advance_calendar_barrier",
            "scalar_percounter_calendar_wait_wave_defer",
        ]
    ),
    "aicpu": frozenset(),
}
PHASES = PHASES_BY_PRODUCER["aicore"]
MARKER_PHASES = frozenset()
OUTER_PHASES = ()
PHASE_ALIASES = {}
PHASE_COLORS = {}
PHASE_DISPLAY_NAMES = {}
PHASE_REPORT_LABELS = {}
RESOLUTION_PHASES = frozenset()
WORK_PHASES = PHASES


def canonical_sched_phase(phase: str) -> str:
    return phase


def has_standalone_resolve(records, nested_resolve_ids):
    return False


def nested_resolve_record_ids(records):
    return set()


def scheduler_thread_role(records, assigned_thread_indices, thread_idx, nested_resolve_ids):
    return "Scheduler"
