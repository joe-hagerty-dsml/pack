# User acceptance testing

UAT here means: *can a competent user, reading only the documentation, reach
the documented outcome?* Each scenario states the goal, the steps, and the
observable acceptance criterion. Every one is backed by an automated test, so
the document cannot quietly go stale.

## How to run the acceptance suite

```bash
pip install -e ".[dev]"
pytest -q                    # 119 passed, 1 skipped
pip install -e ".[dev,dispatch]"
pytest -q                    # 138 passed
```

The dispatch scenarios (UAT-51 onward) need the `dispatch` extra, which pulls
`arb` and `nodal` from git. Without it they skip rather than fail: the physics
must install and test on `numpy` and `scipy` alone.

## Scenarios

### Equipment identity

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-01 | Interpret a vendor nameplate | `get_sku("generic_lfp_20ft")` | Cell, module, rack and enclosure counts multiply out to the nameplate | `test_sku.py::test_topology_multiplies_out` |
| UAT-02 | Catch a mis-entered nameplate | Nameplate above the DC inventory | `ValueError` naming both energies | `test_a_stack_cannot_deliver_more_than_it_holds` |
| UAT-03 | Size cell-level heat correctly | `sku.cell_current_at_rated_a` | Divides by the parallel count, not just the series count | `test_per_cell_current_divides_by_the_parallel_count` |
| UAT-04 | Keep the catalog trustworthy | Every entry in `CATALOG` | Internally consistent and of plausible duration | `test_every_catalog_entry_is_internally_consistent`, `test_every_catalog_entry_has_a_sane_duration` |
| UAT-05 | Separate measurement from datasheet | `sku.with_commissioned(...)` | `datasheet_confidence` becomes `commissioned` | `test_commissioned_values_are_marked_as_such` |

### Telemetry

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-06 | Address a point by structure | `PointName.parse(tag)` | Round-trips, and `parent("rack")` finds the container | `test_telemetry.py::test_point_name_round_trips`, `test_point_name_finds_its_container` |
| UAT-07 | Reject a malformed tag | Unknown signal or level token | `ValueError` rather than a silently empty selection | `test_unknown_signal_in_a_tag_is_rejected`, `test_unrecognised_level_token_is_rejected` |
| UAT-08 | Catch a scaling error | A 48 V cell voltage | Flagged `OUT_OF_RANGE`, value preserved | `test_out_of_range_values_are_flagged_not_dropped` |
| UAT-09 | Keep a gap a gap | `NaN` in the input | Flagged `MISSING`, never coerced to zero | `test_nan_is_missing_not_zero` |
| UAT-10 | Fit on real data only | `frame.mask(...)` | Excludes substituted values | `test_quality_usable_excludes_invented_values` |
| UAT-11 | Catch a bad historian merge | Duplicated timestamps | Rejected at construction | `test_duplicate_timestamps_are_rejected` |
| UAT-12 | Reconstruct a deadband archive | `resample(60.0)` | Holds the last value; does not invent a ramp | `test_hold_reconstruction_does_not_invent_a_ramp` |
| UAT-13 | Know when a hold is a guess | A long gap | Reconstructed samples marked `STALE` | `test_hold_marks_long_held_samples_stale` |
| UAT-14 | Query a whole population | `frame.select("cell_voltage")` | Gathers every matching tag; raises on an absent signal | `test_select_gathers_a_whole_population`, `test_select_on_an_absent_signal_raises` |

### Physics — voltage and state

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-15 | Trust the OCV curves | Every chemistry | Monotonic, self-inverting, clamped rather than extrapolated | `test_physics.py::test_ocv_is_monotonic_for_every_chemistry`, `test_ocv_inverts_itself`, `test_ocv_clamps_rather_than_extrapolating` |
| UAT-16 | Learn when SOC is unobservable | `soc_uncertainty_from_voltage` on LFP | Plateau exists on LFP, not NMC, and destroys observability | `test_lfp_has_a_plateau_and_nmc_does_not`, `test_lfp_plateau_destroys_soc_observability` |
| UAT-17 | See hysteresis for what it is | LFP charge/discharge paths | Comparable in size to the whole plateau rise | `test_lfp_hysteresis_is_comparable_to_the_whole_plateau_rise` |
| UAT-18 | Simulate a cell | `TheveninECM` | Terminal voltage below OCV on discharge; charge conserved; step-size independent | `test_discharge_pulls_terminal_voltage_below_open_circuit`, `test_coulomb_counting_conserves_charge`, `test_simulation_is_independent_of_step_size` |
| UAT-19 | Model hysteresis dynamically | A current reversal | A state with a rate, not an instantaneous switch | `test_hysteresis_is_a_state_not_a_switch` |

### Physics — identification

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-20 | Identify resistance from a pulse | `identify_from_pulse(...)` | Recovers the time constant at fast cadence | `test_fast_sampling_recovers_the_time_constant` |
| UAT-21 | Trend something that survives the archive | `r_total_ohm` across cadences | Total recovered to within a few percent; the split is not | `test_the_total_resistance_survives_any_cadence_but_the_split_does_not` |
| UAT-22 | Be told when the split is meaningless | A slow archive | `r0_is_sampling_limited` set | `test_sampling_limitation_is_flagged` |
| UAT-23 | Avoid the OCV-drift artifact | Pass `ocv` and `capacity_ah` | Time constant corrected from several seconds to the true value | `test_removing_the_ocv_trajectory_fixes_the_time_constant` |
| UAT-24 | Refuse an unusable window | No current step | `ValueError` rather than a fit of noise | `test_a_window_with_no_step_is_rejected` |
| UAT-25 | Compare across seasons | `normalize_to_reference` | Undoes the temperature and SOC correction exactly | `test_normalizing_undoes_the_correction` |

### Physics — heat

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-26 | Get the reversible sign right | `bernardi_heat` on charge and discharge | Changes sign with current; a low-rate charge can be net endothermic | `test_reversible_heat_changes_sign_with_current_direction`, `test_a_low_rate_charge_can_be_net_endothermic` |
| UAT-27 | Know which term dominates | Low versus high rate | Reversible dominates at low rate only | `test_reversible_term_dominates_at_low_rate_and_not_at_high` |
| UAT-28 | Integrate a thermal node | `LumpedThermal` | Reaches the analytic steady state; step-size independent | `test_thermal_node_reaches_the_analytic_steady_state`, `test_thermal_integration_is_step_size_independent` |
| UAT-29 | Trend cooling conductance | `coolant_effectiveness` | Recovered from quasi-steady operation; refused without heat | `test_conductance_is_recovered_from_quasi_steady_operation`, `test_conductance_estimate_refuses_a_window_without_heat` |

### Physics — degradation

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-30 | Project fade plausibly | `DegradationModel().project(...)` | Grid lifetime in the right decade; hotter is materially shorter; a lower resting SOC helps | `test_default_rates_give_a_plausible_grid_lifetime`, `test_hotter_operation_shortens_life_substantially`, `test_resting_at_a_lower_state_of_charge_helps` |
| UAT-31 | Combine mechanisms correctly | `combine_fade` | Quadrature, not addition | `test_mechanisms_combine_in_quadrature_not_linearly` |
| UAT-32 | Be told the split is unidentifiable | Fit a constant-duty history | `split_identifiable` is `False` | `test_the_mechanism_split_is_unidentifiable_at_constant_duty` |
| UAT-33 | Make the split identifiable | Fit a history with a temperature swing | `split_identifiable` becomes `True` | `test_a_temperature_swing_makes_the_split_identifiable` |
| UAT-34 | Stay inside the model | Project past the fitted range, and past the knee | Both flagged, not silently extrapolated | `test_projection_past_the_fitted_range_is_flagged`, `test_the_knee_is_warned_about_rather_than_extrapolated_through` |
| UAT-35 | Reject a bad history | Capacities that are not fractions | `ValueError` | `test_fit_rejects_a_capacity_history_that_is_not_a_fraction` |

### Power conversion

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-36 | Model a converter | `SandiaPCS` | Efficiency collapses at low load; consumes below self-consumption; clipped at the rating | `test_equipment.py::test_efficiency_collapses_at_low_load`, `test_below_self_consumption_the_unit_consumes`, `test_output_is_clipped_at_the_rating` |
| UAT-37 | Invert consistently | `dc_from_ac` / `ac_from_dc` | Round-trip to solver tolerance; charging less efficient than discharging | `test_dc_from_ac_inverts_ac_from_dc`, `test_charging_is_less_efficient_than_discharging` |
| UAT-38 | Reject a non-physical datasheet | A converter that gains power | `ValueError` | `test_a_converter_cannot_be_a_source`, `test_non_negative_curvature_is_rejected` |
| UAT-39 | Fit a vendor efficiency curve | `fit_sandia_from_efficiency_curve` | Reproduces the curve; refuses points from more than one converter; catches percent-versus-fraction | `test_the_fit_reproduces_the_curve_it_was_given`, `test_the_fit_refuses_points_that_are_not_one_converter`, `test_efficiency_as_a_percentage_is_caught` |
| UAT-40 | Load the real CEC database | `EquipmentDatabase.from_cec_csv(...)` | Parses the SAM file; rejects a file that is not it | `test_cec_csv_rejects_a_file_that_is_not_the_database` |
| UAT-41 | Select on duty, not headline | `best_for(..., duty_profile_w=...)` | Energy weighting exposes the oversizing penalty and changes the selection | `test_energy_weighting_exposes_the_oversizing_penalty`, `test_duty_profile_changes_the_selection` |
| UAT-42 | Know the library's limits | Ask for more than it holds | Says so rather than returning the largest entry | `test_asking_for_more_than_the_library_holds_says_so` |

### Site simulation

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-43 | Never violate a cell limit | `SiteSimulator.run(...)` | Cells stay in their voltage window; power is curtailed instead | `test_simulate.py::test_cells_stay_inside_their_voltage_window`, `test_power_is_curtailed_rather_than_violating_a_limit` |
| UAT-44 | Refuse a meaningless efficiency | An unclosed window | `round_trip_efficiency()` returns `nan` | `test_round_trip_is_not_reported_for_an_unclosed_window` |
| UAT-45 | Report a plausible one | A closed window | Round trip in the expected band, auxiliary load a material share of losses | `test_a_closed_window_gives_a_plausible_round_trip`, `test_auxiliary_load_is_a_material_share_of_losses` |
| UAT-46 | Produce realistic heterogeneity | `ManufacturingSpread`, thermal gradient | Real imbalance; hot-end cells run hotter | `test_manufacturing_spread_produces_real_imbalance`, `test_cells_at_the_hot_end_of_a_rack_run_hotter` |
| UAT-47 | Score a detector on a known fault | `Fault(kind=..., onset_s=..., ramp_s=...)` | Each mode has its documented signature, and ramps gradually | `test_resistance_growth_shows_under_load_and_not_at_rest`, `test_a_soft_short_drains_charge_at_rest`, `test_capacity_fade_moves_state_of_charge_not_resistance`, `test_fault_ramp_is_gradual` |
| UAT-48 | Separate instrument from plant | A sense offset | Ground truth untouched; only telemetry moves | `test_a_sense_offset_leaves_the_true_state_untouched` |
| UAT-49 | Reproduce archive artifacts | `Instrumentation` | Quantized and noisy relative to truth; dropouts take a whole rack; one cell sampled per module | `test_telemetry_is_quantized_and_noisy_relative_to_truth`, `test_comms_dropouts_take_a_whole_rack`, `test_telemetry_samples_one_cell_per_module` |
| UAT-50 | Catch a mis-specified fault | A fault targeting nothing | `ValueError` | `test_a_fault_targeting_nothing_is_an_error` |

### Degradation-aware dispatch

| ID | Goal | Steps | Acceptance criterion | Traced to |
|---|---|---|---|---|
| UAT-51 | Price throughput | `marginal_degradation_cost(...)` | Scales with replacement price and end-of-life threshold; rejects a negative price | `test_dispatch.py::test_cost_scales_with_replacement_price`, `test_a_stricter_end_of_life_raises_the_cost`, `test_invalid_replacement_cost_is_rejected` |
| UAT-52 | Keep the marginal figure marginal | `pricing.usd_per_mwh` | Calendar fade has already dropped out; it is not discounted again | `test_marginal_cost_already_excludes_calendar_fade` |
| UAT-53 | Separate marginal from average | `fully_allocated_usd_per_mwh` | Always strictly above the marginal figure | `test_fully_allocated_always_exceeds_marginal`, `test_avoidable_is_never_above_the_total` |
| UAT-54 | Price heat correctly | 10 °C versus 40 °C | Heat raises both the damage and the marginal cost | `test_degradation_costs_more_when_hot`, `test_heat_raises_both_the_damage_and_the_marginal_cost` |
| UAT-55 | Derate an aged asset | `derated_spec(...)` | Usable energy scales with state of health; efficiency split symmetrically; impossible inputs rejected | `test_state_of_health_scales_usable_energy`, `test_round_trip_efficiency_is_split_symmetrically`, `test_an_impossible_efficiency_is_rejected`, `test_an_impossible_soc_window_is_rejected` |
| UAT-56 | Close the loop | `closed_loop_dispatch(...)` | Converges to a self-consistent fixed point | `test_the_loop_converges_to_a_fixed_point`, `test_the_fixed_point_is_self_consistent` |
| UAT-57 | See the price change behavior | Priced versus free throughput | Pricing degradation strictly reduces throughput; an aged asset is dispatched within its real capacity | `test_pricing_degradation_reduces_throughput`, `test_an_aged_asset_is_dispatched_within_its_real_capacity` |
| UAT-58 | Refuse a meaningless study | A flat price series | `ValueError` rather than an arbitrary schedule | `test_a_degenerate_price_series_is_rejected` |

## Figures

Every figure in [figures/](figures) is produced by
[`make_figures.py`](figures/make_figures.py) from the public API, with no
hand-placed annotations. CI regenerates them and fails on any diff, so a
figure cannot drift from the behavior it illustrates.
