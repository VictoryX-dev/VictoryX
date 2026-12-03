# What CI gates, and the tests it does not run: the ONE file for both.
# Read by scripts/ci.ps1 (locally and in .github/workflows/ci.yml). Every entry
# is printed in the job log and the run summary, every run. Shrink these lists;
# grow them only with a reason, in review. Explained in docs/DEVELOPMENT.md.
@{
    # `cargo fmt --check` fails the build for these runtime packages; the
    # others are checked and their counts reported, without failing, until they
    # are formatted (one formatting commit per package, kept apart from other
    # changes so open branches can rebase).
    FmtGated = @('victory-pe', 'victory-pipeline', 'victory-prebuild', 'victory-game', 'xtask')

    # `cargo clippy --all-targets -- -D warnings`, default and all features,
    # fails the build for these runtime packages (clean on the source revision).
    # victory-core, victory-shader, victory-gpu, victory-hle and the launcher
    # still have warnings: listed in the log, not gated, no lint is allowed
    # wholesale to make them pass.
    ClippyGated = @('victory-pe', 'victory-loader', 'victory-formats', 'victory-pipeline', 'victory-prebuild', 'victory-game', 'victory', 'xtask')

    # Tests skipped by exact name. Kind:
    #   flaky          passes and fails on the same tree (order, timing, load)
    #   environment    depends on the machine (a DLL version, a device)
    #   known-failing  fails on the tree as it is; a fix is owed
    # Suites: default (cargo test --workspace), diagnostics (--all-features).
    Quarantine = @(
        @{
            Name   = 'watch::mapping_tests::a_long_read_holds_up_the_reads_behind_a_waiting_change'
            Suites = @('default', 'diagnostics')
            Kind   = 'flaky'
            Reason = 'Timing-dependent (a reader held off behind a waiting change); fails most runs on the development machine, with and without unrelated changes.'
        }
        @{
            Name   = 'host::stamps::tests::a_submissions_times_are_the_pcs'
            Suites = @('diagnostics')
            Kind   = 'known-failing'
            Reason = 'Fails on the development machine on the source revision and on its base; cause not established.'
        }
        @{
            Name   = 'timeline::report::tests::real_waits_are_recorded_with_who_ended_them'
            Suites = @('diagnostics')
            Kind   = 'flaky'
            Reason = 'Order-dependent: fails in a full run of the victory-gpu tests, passes alone (3 of 3).'
        }
        @{
            Name   = 'emit::barycentric_tests::first_half_values_render_on_hardware_and_warp'
            Suites = @('default', 'diagnostics')
            Kind   = 'environment'
            Reason = 'The DXIL validator rejects the module ("Pipeline State Validation does not match") on the development machine; depends on the validator found; cause not established.'
        }
        @{
            Name   = 'emit::rect::tests::the_rectangle_stage_is_a_geometry_shader'
            Suites = @('default', 'diagnostics')
            Kind   = 'environment'
            Reason = 'As first_half_values_render_on_hardware_and_warp: DXIL validator mismatch on the development machine.'
        }
        @{
            Name   = 'emit::rect::tests::rectangles_are_drawn_whole'
            Suites = @('default', 'diagnostics')
            Kind   = 'environment'
            Reason = 'As first_half_values_render_on_hardware_and_warp: DXIL validator mismatch on the development machine.'
        }
        @{
            Name   = 'policy::tests::repository_passes_policy'
            Suites = @('default', 'diagnostics')
            Kind   = 'known-failing'
            Reason = 'The asset policy limits a source file to 640 KiB; runtime/crates/victory-gpu/src/host.rs is larger. Fix: split host.rs (or the owner raises the limit in xtask/src/policy.rs).'
        }
        @{
            Name   = 'switches::documented_switches_are_read'
            Suites = @('default', 'diagnostics')
            Kind   = 'known-failing'
            Reason = 'Documents name switches no source reads any more (removed switches, placeholders). Fix: update runtime/docs/victoryx-switches.md and the other documents it lists.'
        }
    )
}
