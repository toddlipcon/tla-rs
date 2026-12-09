use std::fs;
use std::process::{Command, Output};
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn run_spec(tla: &str, cfg: Option<&str>, extra_args: &[&str]) -> Output {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tla_rs_cli_tlc_compat_{}_{}",
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    let tla_path = dir.join("Spec.tla");
    fs::write(&tla_path, tla).expect("write tla");
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_tla"));
    cmd.arg(&tla_path);
    if let Some(cfg_src) = cfg {
        let cfg_path = dir.join("Spec.cfg");
        fs::write(&cfg_path, cfg_src).expect("write cfg");
        cmd.arg("--config").arg(&cfg_path);
    }
    cmd.args(extra_args);
    let output = cmd.output().expect("run tla");
    let _ = fs::remove_dir_all(&dir);
    output
}

#[test]
fn tlc_compat_pass_emits_exit_0_and_state_metrics_line() {
    let tla = r#"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x \in {0, 1, 2}
Next == x' = x
Inv == x >= 0
===="#;
    let out = run_spec(tla, None, &["--tlc-compat"]);
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("3 states generated, 3 distinct states found, 0 states left on queue."),
        "expected TLC metrics line in stdout, got:\n{stdout}"
    );

    // Without --tlc-compat, stdout remains unchanged (no TLC metrics line).
    let default_out = run_spec(tla, None, &[]);
    assert_eq!(default_out.status.code(), Some(0));
    let default_stdout = String::from_utf8_lossy(&default_out.stdout);
    assert!(!default_stdout.contains("states left on queue."));
}

#[test]
fn tlc_compat_empty_init_emits_exit_0_and_zero_states_line() {
    let tla = r#"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x \in {}
Next == x' = x
Inv == x = 0
===="#;
    let out = run_spec(tla, None, &["--tlc-compat"]);
    assert_eq!(out.status.code(), Some(0));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        stdout.contains("0 states generated, 0 distinct states found, 0 states left on queue."),
        "expected 0-state TLC metrics line, got:\n{stdout}"
    );
}

#[test]
fn tlc_compat_exit_codes_for_violations_and_errors() {
    // 10: ASSUME violation
    let out = run_spec(
        "---- MODULE Spec ----\nVARIABLE x\nASSUME FALSE\nInit == x = 0\nNext == x' = x\n====",
        None,
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(10), "ASSUME violation -> 10");

    // 11: Deadlock
    let out = run_spec(
        "---- MODULE Spec ----\nVARIABLE x\nInit == x = 0\nNext == FALSE\n====",
        None,
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(11), "Deadlock -> 11");

    // 12: Invariant violation (and default CLI still returns 1)
    let inv_viol = "---- MODULE Spec ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == x = 1\n====";
    let out = run_spec(inv_viol, None, &["--tlc-compat"]);
    assert_eq!(out.status.code(), Some(12), "Invariant violation -> 12");
    let default_out = run_spec(inv_viol, None, &[]);
    assert_eq!(default_out.status.code(), Some(1), "default CLI -> 1");

    // 12: Safety action property violation
    let prop_viol = r#"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = (x + 1) % 2
Spec == Init /\ [][Next]_x
Prop == [][x' = x]_x
===="#;
    let out = run_spec(
        prop_viol,
        Some("SPECIFICATION Spec\nPROPERTY Prop\n"),
        &["--tlc-compat", "--check-liveness"],
    );
    assert_eq!(out.status.code(), Some(12), "Action property violation -> 12");

    // 13: Liveness violation
    let live_viol = r#"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x
Spec == Init /\ [][Next]_x
Prop == <>(x = 1)
===="#;
    let out = run_spec(
        live_viol,
        Some("SPECIFICATION Spec\nPROPERTY Prop\n"),
        &["--tlc-compat", "--check-liveness"],
    );
    assert_eq!(out.status.code(), Some(13), "Liveness violation -> 13");

    // 14: Assert violation
    let out = run_spec(
        "---- MODULE Spec ----\nEXTENDS TLC\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == Assert(FALSE, \"boom\")\n====",
        None,
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(14), "Assert violation -> 14");

    // 75: Spec eval error (Init / Next)
    let out = run_spec(
        "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 1 \\div 0\nNext == x' = x\n====",
        None,
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(75), "Init eval error -> 75");

    // 76: Safety/invariant eval error
    let out = run_spec(
        "---- MODULE Spec ----\nEXTENDS Integers\nVARIABLE x\nInit == x = 0\nNext == x' = x\nInv == (1 \\div 0) = 0\n====",
        None,
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(76), "Invariant eval error -> 76");

    // 77: Liveness eval error
    let live_err = r#"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x
Spec == Init /\ [][Next]_x
Prop == <>((1 \div 0) = 0)
===="#;
    let out = run_spec(
        live_err,
        Some("SPECIFICATION Spec\nPROPERTY Prop\n"),
        &["--tlc-compat", "--check-liveness"],
    );
    assert_eq!(out.status.code(), Some(77), "Liveness eval error -> 77");

    // 150: Spec parse error (top-level syntax error AND deferred unparsed definition)
    let out = run_spec(
        "---- MODULE Spec ----\nVARIABLE\n====",
        None,
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(150), "Top-level parse error -> 150");

    let out = run_spec(
        "---- MODULE Spec ----\nVARIABLE x\nInit == ((\nNext == x' = x\n====",
        None,
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(150), "Unparsed Init error -> 150");

    // 151: Config parse/apply error
    let out = run_spec(
        "---- MODULE Spec ----\nVARIABLE x\nInit == x = 0\nNext == x' = x\n====",
        Some("INVARIANT NoSuchInvariant\n"),
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(151), "Config error -> 151");
}

#[test]
fn tlc_compat_cfg_without_invariant_skips_auto_detected_inv_but_keeps_property() {
    let tla = r#"---- MODULE Spec ----
EXTENDS Integers
VARIABLE x
Init == x = 0
Next == x' = x
Inv == FALSE
GoodProp == [](x = 0)
BadProp == [](x = 1)
Spec == Init /\ [][Next]_x
===="#;

    // With --tlc-compat and a cfg omitting INVARIANT, undeclared `Inv` is NOT checked.
    let out = run_spec(
        tla,
        Some("SPECIFICATION Spec\nPROPERTY GoodProp\n"),
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(0), "undeclared Inv must be skipped under --tlc-compat");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        !stderr.contains("naming convention"),
        "should not warn about naming convention under --tlc-compat: {stderr}"
    );

    // Safety []P from PROPERTY is still checked even when cfg omits INVARIANT.
    let out = run_spec(
        tla,
        Some("SPECIFICATION Spec\nPROPERTY BadProp\n"),
        &["--tlc-compat"],
    );
    assert_eq!(out.status.code(), Some(12), "PROPERTY []P violation -> 12");

    // Without --tlc-compat, existing auto-detection of `Inv` is preserved.
    let default_out = run_spec(tla, Some("SPECIFICATION Spec\nPROPERTY GoodProp\n"), &[]);
    assert_eq!(default_out.status.code(), Some(1));
}
