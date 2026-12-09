use tla_checker::ast::Env;
use tla_checker::checker::{CheckResult, CheckerConfig, check};
use tla_checker::parser::parse;

/// `ENABLED` in the next-state relation is evaluated while states are generated,
/// as in TLC: `B` may only fire once `A` is disabled.
const SPEC: &str = r#"---- MODULE enabled_in_next ----
EXTENDS Naturals
VARIABLES x, y
Init == x = 0 /\ y = 0
A == x < 2 /\ x' = x + 1 /\ y' = y
B == ~ENABLED A /\ y < 2 /\ y' = y + 1 /\ x' = x
Next == A \/ B
InvOrder == y > 0 => x = 2
===="#;

#[test]
fn enabled_guards_an_action_of_the_next_state_relation() {
    let spec = parse(SPEC).expect("spec parses");
    let config = CheckerConfig {
        allow_deadlock: true,
        quiet: true,
        ..CheckerConfig::default()
    };
    let result = check(&spec, &Env::new(), &config);
    let CheckResult::Ok(stats) = result else {
        panic!("expected a clean check, got {result:?}");
    };
    assert_eq!(stats.states_explored, 5);
}

#[test]
fn enabled_in_init_without_reading_unbound_vars_matches_tlc() {
    let const_in_init = r#"---- MODULE enabled_const_init ----
EXTENDS Integers
VARIABLE x
Init == x \in (CASE ENABLED (<<TRUE, FALSE>>[1]) -> {0, 1})
Next == x' = x
Inv == x >= 0
===="#;
    let spec = parse(const_in_init).expect("spec parses");
    let config = CheckerConfig {
        allow_deadlock: true,
        quiet: true,
        ..CheckerConfig::default()
    };
    let result = check(&spec, &Env::new(), &config);
    let CheckResult::Ok(stats) = result else {
        panic!("expected Ok for constant ENABLED in Init, got {result:?}");
    };
    assert_eq!(stats.states_explored, 2);

    let primed_in_init = r#"---- MODULE enabled_primed_init ----
EXTENDS Integers
VARIABLE x
Init == x \in (IF ENABLED (x' = 1) THEN {0} ELSE {2})
Next == x' = x
Inv == x = 0
===="#;
    let spec = parse(primed_in_init).expect("spec parses");
    let result = check(&spec, &Env::new(), &config);
    let CheckResult::Ok(stats) = result else {
        panic!("expected Ok for primed-only ENABLED in Init, got {result:?}");
    };
    assert_eq!(stats.states_explored, 1);

    let unbound_var_in_init = r#"---- MODULE enabled_unbound_init ----
EXTENDS Integers
VARIABLE x
Init == x \in (IF ENABLED (x = 0) THEN {0} ELSE {1})
Next == x' = x
Inv == x = 0
===="#;
    let spec = parse(unbound_var_in_init).expect("spec parses");
    let result = check(&spec, &Env::new(), &config);
    assert!(
        matches!(result, CheckResult::InitError(_)),
        "ENABLED reading unbound state var in Init must error like TLC, got {result:?}"
    );
}
