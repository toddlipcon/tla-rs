use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicUsize, Ordering};

static COUNTER: AtomicUsize = AtomicUsize::new(0);

fn temp_dir(label: &str) -> PathBuf {
    let id = COUNTER.fetch_add(1, Ordering::Relaxed);
    let dir = std::env::temp_dir().join(format!(
        "tla_rs_cli_module_path_{}_{}_{}",
        label,
        std::process::id(),
        id
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn module_path_flag_and_tla_library_resolve_external_instance_and_extends() {
    let lib_dir = temp_dir("lib");
    let empty_dir = temp_dir("empty");
    let spec_dir = temp_dir("spec");

    let lib_src = r#"---- MODULE ExternalRecLib ----
EXTENDS Integers
Any(S) == CHOOSE x \in S : TRUE
RECURSIVE SetSum(_)
SetSum(S) == IF S = {} THEN 0 ELSE LET x == Any(S) IN x + SetSum(S \ {x})
===="#;
    fs::write(lib_dir.join("ExternalRecLib.tla"), lib_src).expect("write lib");

    let spec_src = r#"---- MODULE Spec ----
EXTENDS Integers
R == INSTANCE ExternalRecLib
VARIABLE x
Init == x = R!SetSum({1, 2, 3})
Next == x' = x
Inv == x = 6
===="#;
    let spec_path = spec_dir.join("Spec.tla");
    fs::write(&spec_path, spec_src).expect("write spec");

    // 1. Fails when library is not on search path
    let out = Command::new(env!("CARGO_BIN_EXE_tla"))
        .arg(&spec_path)
        .arg("--tlc-compat")
        .env_remove("TLA_LIBRARY")
        .output()
        .expect("run tla");
    assert_ne!(out.status.code(), Some(0), "should fail without search path");

    // 2. Resolves via --module-path
    let out = Command::new(env!("CARGO_BIN_EXE_tla"))
        .arg(&spec_path)
        .arg("--tlc-compat")
        .arg("--module-path")
        .arg(&lib_dir)
        .env_remove("TLA_LIBRARY")
        .output()
        .expect("run tla");
    assert_eq!(
        out.status.code(),
        Some(0),
        "--module-path should resolve ExternalRecLib: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 3. Resolves via TLA_LIBRARY (multi-entry path list)
    let joined = std::env::join_paths([&empty_dir, &lib_dir]).expect("join paths");
    let out = Command::new(env!("CARGO_BIN_EXE_tla"))
        .arg(&spec_path)
        .arg("--tlc-compat")
        .env("TLA_LIBRARY", &joined)
        .output()
        .expect("run tla");
    assert_eq!(
        out.status.code(),
        Some(0),
        "TLA_LIBRARY should resolve ExternalRecLib: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 4. Resolves EXTENDS as well as INSTANCE
    let ext_spec_src = r#"---- MODULE ExtSpec ----
EXTENDS Integers, ExternalRecLib
VARIABLE x
Init == x = SetSum({2, 4, 6})
Next == x' = x
Inv == x = 12
===="#;
    let ext_spec_path = spec_dir.join("ExtSpec.tla");
    fs::write(&ext_spec_path, ext_spec_src).expect("write ext spec");
    let out = Command::new(env!("CARGO_BIN_EXE_tla"))
        .arg(&ext_spec_path)
        .arg("--tlc-compat")
        .arg("--module-path")
        .arg(&lib_dir)
        .env_remove("TLA_LIBRARY")
        .output()
        .expect("run tla");
    assert_eq!(
        out.status.code(),
        Some(0),
        "--module-path should resolve EXTENDS ExternalRecLib: stderr={}",
        String::from_utf8_lossy(&out.stderr)
    );

    // 5. Spec-local module takes precedence over --module-path / TLA_LIBRARY
    let local_override = r#"---- MODULE ExternalRecLib ----
EXTENDS Integers
SetSum(S) == 99
===="#;
    fs::write(spec_dir.join("ExternalRecLib.tla"), local_override).expect("write local override");
    let out = Command::new(env!("CARGO_BIN_EXE_tla"))
        .arg(&spec_path)
        .arg("--tlc-compat")
        .arg("--module-path")
        .arg(&lib_dir)
        .env_remove("TLA_LIBRARY")
        .output()
        .expect("run tla");
    assert_eq!(
        out.status.code(),
        Some(12),
        "spec-local module must take precedence over --module-path (x=99 violates Inv x=6)"
    );

    let _ = fs::remove_dir_all(&lib_dir);
    let _ = fs::remove_dir_all(&empty_dir);
    let _ = fs::remove_dir_all(&spec_dir);
}
