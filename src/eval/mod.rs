mod ast_utils;
mod candidates;
mod combinatorics;
mod context;
mod core;
mod diagnostics;
mod enumerate;
mod error;
mod global_state;
mod helpers;
mod init;
mod recursive;
mod state;
mod walk;

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::ast::{Env, Expr};

pub type Definitions = crate::ast::DefinitionMap;
pub type ResolvedInstances = BTreeMap<Arc<str>, Definitions>;

#[derive(Debug, Clone)]
pub struct ParameterizedInstance {
    pub params: Vec<Arc<str>>,
    pub module_defs: Definitions,
    pub substitutions: Vec<(Arc<str>, Expr)>,
}

pub type ParameterizedInstances = BTreeMap<Arc<str>, ParameterizedInstance>;

pub use self::context::{eval_with_context, eval_with_instances};
pub use self::core::eval;
pub use self::diagnostics::explain_invariant_failure;
pub use self::error::EvalError;
pub use self::global_state::{
    CheckerStats, EnumCaps, EvalContext, clear_resolved_instances, enum_caps, reset_tlc_state,
    resolved_instance_def_names, resolved_instance_vars, set_checker_level, set_enum_caps,
    set_parameterized_instances, set_random_seed, set_resolved_instance_vars,
    set_resolved_instances, set_symbolic_integers, symbolic_integers, update_checker_stats,
};
#[cfg(feature = "profiling")]
pub use self::global_state::{
    ProfilingStats, get_profiling_stats, report_profiling_stats, reset_profiling_stats,
};
pub use self::init::init_states;
pub use self::state::{
    is_action_enabled, make_primed_names, next_states, next_states_with_guards, state_to_env,
};

pub(crate) use self::ast_utils::{
    contains_enabled, contains_free_prime_ref, contains_prime_ref, expr_contains, expr_references,
    parameterized_let_op, primes_parameter, reaches_temporal, references_state,
    refers_through_definitions, uses_run_dependent_builtin,
};
pub(crate) use self::global_state::with_state_vars;
pub(crate) use self::helpers::eval_set;
pub(crate) use self::state::angle_action_enabled_in;
pub use self::walk::{EngineOverride, set_allow_unassigned_stutter, set_use_inference_engine};

/// `defs` with the definitions of the instance `alias` under their
/// [`instance_key`](crate::ast::instance_key)s, by which they refer to each
/// other, as its operators are evaluated: a name of `defs`, which a `WITH`
/// expression or an argument substituted into them refers to, keeps its
/// definition.
pub(crate) fn with_instance_definitions(
    defs: &Definitions,
    alias: &str,
    instance_defs: &Definitions,
) -> Definitions {
    let prefix = crate::ast::instance_key(alias, "");
    let mut merged = defs.clone();
    for (name, def) in instance_defs
        .range::<str, _>((
            std::ops::Bound::Included(&*prefix),
            std::ops::Bound::Unbounded,
        ))
        .take_while(|(name, _)| name.starts_with(&*prefix))
    {
        merged.insert(name.clone(), def.clone());
    }
    merged
}

/// The arguments of a parameterized instance `P(args)` as they are substituted
/// for its parameters: an argument that reads no state variable by its value,
/// and any other as the expression itself, so `P(s)!Step` primes `s` and
/// `UNCHANGED` of the parameter leaves `s` unchanged. Without `vars`, every
/// argument is substituted as an expression.
pub(crate) fn instance_arguments(
    args: &[Expr],
    env: &mut Env,
    defs: &Definitions,
    vars: Option<&[Arc<str>]>,
) -> Vec<Expr> {
    args.iter()
        .map(|arg| match vars {
            Some(vars) if !ast_utils::references_state(arg, vars, defs) => {
                eval(arg, env, defs).map_or_else(|_| arg.clone(), Expr::Lit)
            }
            _ => arg.clone(),
        })
        .collect()
}

pub(crate) fn resolve_parameterized_defs_symbolic(
    param_inst: &ParameterizedInstance,
    inst_arg_exprs: Vec<Expr>,
) -> Definitions {
    use crate::substitution::{apply_substitutions, substitute_expr};

    let param_subs: Vec<(Arc<str>, Expr)> = param_inst
        .params
        .iter()
        .cloned()
        .zip(inst_arg_exprs)
        .collect();

    let substituted_subs: Vec<(Arc<str>, Expr)> = param_inst
        .substitutions
        .iter()
        .map(|(name, expr)| (name.clone(), substitute_expr(expr, &param_subs)))
        .collect();

    let mut all_subs = param_subs;
    all_subs.extend(substituted_subs);
    apply_substitutions(&param_inst.module_defs, &all_subs)
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::Arc;

    use crate::ast::{Env, Expr, IntDomain, State, Value};

    use super::*;

    fn var(name: &str) -> Arc<str> {
        Arc::from(name)
    }

    #[test]
    fn string_is_decided_by_membership_and_not_enumerated() {
        let mut env = Env::new();
        crate::stdlib::load_builtins(&mut env);
        let defs = Definitions::new();
        let member = |value: Value, env: &mut Env| {
            eval(
                &Expr::In(
                    Box::new(Expr::Lit(value)),
                    Box::new(Expr::Var(var("STRING"))),
                ),
                env,
                &defs,
            )
        };
        assert_eq!(
            member(Value::Str("a".into()), &mut env).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(member(Value::Int(3), &mut env).unwrap(), Value::Bool(false));
        let every = Expr::Forall(
            var("s"),
            Box::new(Expr::Var(var("STRING"))),
            Box::new(Expr::Lit(Value::Bool(true))),
        );
        let error = eval(&every, &mut env, &defs).unwrap_err().to_string();
        assert!(error.contains("STRING"), "{error}");
    }

    #[test]
    fn a_record_key_that_is_not_an_identifier_is_printed_escaped() {
        let record = Value::Record(Arc::new(
            [(Arc::from("a\"b"), Value::Int(1))].into_iter().collect(),
        ));
        assert_eq!(crate::checker::format_value(&record), r#"("a\"b" :> 1)"#);
    }

    #[test]
    fn quoted_strings_escape_what_a_literal_cannot_hold() {
        assert_eq!(crate::ast::quote_string("a\"b\\c\nd"), r#""a\"b\\c\nd""#);
    }

    #[test]
    fn unchanged_expands_nested_tuple_definitions() {
        let tuple =
            |names: &[&str]| Expr::TupleLit(names.iter().map(|n| Expr::Var(var(n))).collect());
        let definition = |body: Expr| (vec![], Arc::new(body));
        let defs: Definitions = [
            (var("vars"), definition(tuple(&["x", "y"]))),
            (var("tvars"), definition(tuple(&["vars", "l"]))),
            (var("alias"), definition(Expr::Var(var("y")))),
            (
                var("deep"),
                definition(Expr::TupleLit(vec![
                    tuple(&["x"]),
                    tuple(&["alias", "tvars"]),
                ])),
            ),
            (var("loop"), definition(Expr::Var(var("loop")))),
            (
                var("sum"),
                definition(Expr::Add(
                    Box::new(Expr::Var(var("x"))),
                    Box::new(Expr::Var(var("y"))),
                )),
            ),
        ]
        .into_iter()
        .collect();
        let expand = |names: &[&str]| -> Vec<Arc<str>> {
            core::expand_unchanged_vars(&names.iter().map(|n| var(n)).collect::<Vec<_>>(), &defs)
        };
        assert_eq!(expand(&["tvars"]), [var("x"), var("y"), var("l")]);
        assert_eq!(expand(&["deep"]), [var("x"), var("y"), var("l")]);
        assert_eq!(expand(&["vars", "x"]), [var("x"), var("y")]);
        assert_eq!(expand(&["loop"]), [var("loop")]);
        assert_eq!(expand(&["sum"]), [var("sum")]);
    }

    #[test]
    fn engine_override_restores_previous_selection_on_drop() {
        let before = super::walk::walk_enabled();
        {
            let _override = EngineOverride::new(true, false);
            assert!(
                !super::walk::walk_enabled(),
                "an EngineOverride selecting inference must deselect the walker while held"
            );
        }
        assert_eq!(
            super::walk::walk_enabled(),
            before,
            "the previous engine selection must be restored when the override drops"
        );
    }

    fn lit_int(n: i64) -> Expr {
        Expr::Lit(Value::Int(n))
    }

    fn lit_bool(b: bool) -> Expr {
        Expr::Lit(Value::Bool(b))
    }

    fn var_expr(name: &str) -> Expr {
        Expr::Var(var(name))
    }

    fn prime_expr(name: &str) -> Expr {
        Expr::Prime(var(name))
    }

    fn eq(l: Expr, r: Expr) -> Expr {
        Expr::Eq(Box::new(l), Box::new(r))
    }

    fn and(l: Expr, r: Expr) -> Expr {
        Expr::And(Box::new(l), Box::new(r))
    }

    fn or(l: Expr, r: Expr) -> Expr {
        Expr::Or(Box::new(l), Box::new(r))
    }

    fn add(l: Expr, r: Expr) -> Expr {
        Expr::Add(Box::new(l), Box::new(r))
    }

    fn in_set(elem: Expr, set: Expr) -> Expr {
        Expr::In(Box::new(elem), Box::new(set))
    }

    fn set_range(lo: Expr, hi: Expr) -> Expr {
        Expr::SetRange(Box::new(lo), Box::new(hi))
    }

    fn set_enum(elems: Vec<Expr>) -> Expr {
        Expr::SetEnum(elems)
    }

    fn cartesian(sets: Vec<Expr>) -> Expr {
        Expr::Cartesian(sets)
    }

    fn tuple_lit(elems: Vec<Expr>) -> Expr {
        Expr::TupleLit(elems)
    }

    fn defs() -> Definitions {
        BTreeMap::new()
    }

    #[test]
    fn cartesian_three_way_yields_flat_triples() {
        let d = defs();
        let mut env = Env::new();
        let expr = cartesian(vec![
            set_enum(vec![lit_int(1)]),
            set_enum(vec![lit_int(2)]),
            set_enum(vec![lit_int(3)]),
        ]);
        let result = eval(&expr, &mut env, &d).unwrap();
        let expected = Value::set(
            [Value::tuple(vec![
                Value::Int(1),
                Value::Int(2),
                Value::Int(3),
            ])]
            .into_iter()
            .collect(),
        );
        assert_eq!(result, expected);
    }

    #[test]
    fn cartesian_flat_triple_is_a_member() {
        let d = defs();
        let mut env = Env::new();
        let set = cartesian(vec![
            set_enum(vec![lit_int(1)]),
            set_enum(vec![lit_int(2)]),
            set_enum(vec![lit_int(3)]),
        ]);
        let member = in_set(tuple_lit(vec![lit_int(1), lit_int(2), lit_int(3)]), set);
        assert_eq!(eval(&member, &mut env, &d).unwrap(), Value::Bool(true));
    }

    #[test]
    fn cartesian_right_paren_stays_nested() {
        let d = defs();
        let mut env = Env::new();
        let expr = cartesian(vec![
            set_enum(vec![lit_int(1)]),
            cartesian(vec![set_enum(vec![lit_int(2)]), set_enum(vec![lit_int(3)])]),
        ]);
        let result = eval(&expr, &mut env, &d).unwrap();
        let expected = Value::set(
            [Value::tuple(vec![
                Value::Int(1),
                Value::tuple(vec![Value::Int(2), Value::Int(3)]),
            ])]
            .into_iter()
            .collect(),
        );
        assert_eq!(result, expected);
    }

    #[test]
    fn cartesian_left_paren_stays_nested() {
        let d = defs();
        let mut env = Env::new();
        let expr = cartesian(vec![
            cartesian(vec![set_enum(vec![lit_int(1)]), set_enum(vec![lit_int(2)])]),
            set_enum(vec![lit_int(3)]),
        ]);
        let result = eval(&expr, &mut env, &d).unwrap();
        let expected = Value::set(
            [Value::tuple(vec![
                Value::tuple(vec![Value::Int(1), Value::Int(2)]),
                Value::Int(3),
            ])]
            .into_iter()
            .collect(),
        );
        assert_eq!(result, expected);
    }

    #[test]
    fn cartesian_two_way_unchanged() {
        let d = defs();
        let mut env = Env::new();
        let expr = cartesian(vec![set_enum(vec![lit_int(1)]), set_enum(vec![lit_int(2)])]);
        let result = eval(&expr, &mut env, &d).unwrap();
        let expected = Value::set(
            [Value::tuple(vec![Value::Int(1), Value::Int(2)])]
                .into_iter()
                .collect(),
        );
        assert_eq!(result, expected);
    }

    #[test]
    fn eval_bool_true() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(&lit_bool(true), &mut env, &d).unwrap();
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn eval_bool_false() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(&lit_bool(false), &mut env, &d).unwrap();
        assert_eq!(result, Value::Bool(false));
    }

    #[test]
    fn eval_int_literal() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(&lit_int(42), &mut env, &d).unwrap();
        assert_eq!(result, Value::Int(42));
    }

    #[test]
    fn eval_addition() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(&add(lit_int(3), lit_int(4)), &mut env, &d).unwrap();
        assert_eq!(result, Value::Int(7));
    }

    fn div(l: Expr, r: Expr) -> Expr {
        Expr::Div(Box::new(l), Box::new(r))
    }

    fn modulo(l: Expr, r: Expr) -> Expr {
        Expr::Mod(Box::new(l), Box::new(r))
    }

    #[test]
    fn eval_floored_div_and_mod() {
        let d = defs();
        let mut env = Env::new();
        let cases = [
            (div(lit_int(-7), lit_int(2)), -4),
            (modulo(lit_int(-7), lit_int(2)), 1),
            (div(lit_int(7), lit_int(-2)), -4),
            (div(lit_int(7), lit_int(2)), 3),
            (modulo(lit_int(7), lit_int(2)), 1),
        ];
        for (expr, expected) in cases {
            assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Int(expected));
        }
        assert!(eval(&modulo(lit_int(7), lit_int(-2)), &mut env, &d).is_err());
    }

    #[test]
    fn eval_division_by_zero_errors() {
        let d = defs();
        let mut env = Env::new();
        assert!(eval(&div(lit_int(1), lit_int(0)), &mut env, &d).is_err());
        assert!(eval(&modulo(lit_int(1), lit_int(0)), &mut env, &d).is_err());
    }

    fn symbolic_int_env() -> Env {
        let mut env = Env::new();
        env.insert(var("Nat"), Value::IntSet(IntDomain::Nat));
        env.insert(var("Int"), Value::IntSet(IntDomain::Int));
        env
    }

    #[test]
    fn symbolic_int_membership() {
        let d = defs();
        let mut env = symbolic_int_env();
        let cases = [
            (in_set(lit_int(5), var_expr("Nat")), true),
            (in_set(lit_int(-3), var_expr("Nat")), false),
            (in_set(lit_int(-3), var_expr("Int")), true),
            (in_set(lit_int(150), var_expr("Nat")), true),
            (in_set(lit_int(-150), var_expr("Int")), true),
            (
                in_set(
                    lit_int(4),
                    Expr::SetMinus(
                        Box::new(var_expr("Nat")),
                        Box::new(set_enum(vec![lit_int(0)])),
                    ),
                ),
                true,
            ),
            (
                in_set(
                    lit_int(0),
                    Expr::SetMinus(
                        Box::new(var_expr("Nat")),
                        Box::new(set_enum(vec![lit_int(0)])),
                    ),
                ),
                false,
            ),
            (
                in_set(
                    lit_int(-1),
                    Expr::Union(
                        Box::new(var_expr("Nat")),
                        Box::new(set_enum(vec![lit_int(-1)])),
                    ),
                ),
                true,
            ),
        ];
        for (expr, expected) in cases {
            assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Bool(expected));
        }
    }

    #[test]
    fn symbolic_int_is_finite_set_false() {
        let d = defs();
        let mut env = symbolic_int_env();
        let nat = Expr::IsFiniteSet(Box::new(var_expr("Nat")));
        let int = Expr::IsFiniteSet(Box::new(var_expr("Int")));
        assert_eq!(eval(&nat, &mut env, &d).unwrap(), Value::Bool(false));
        assert_eq!(eval(&int, &mut env, &d).unwrap(), Value::Bool(false));
    }

    #[test]
    fn symbolic_int_enumeration_errors() {
        let d = defs();
        let mut env = symbolic_int_env();
        let enumerating = [
            Expr::Cardinality(Box::new(var_expr("Nat"))),
            Expr::Forall(
                var("n"),
                Box::new(var_expr("Nat")),
                Box::new(lit_bool(true)),
            ),
            Expr::Powerset(Box::new(var_expr("Nat"))),
        ];
        for expr in enumerating {
            assert!(eval(&expr, &mut env, &d).is_err());
        }
    }

    #[test]
    fn eval_enum_caps_configurable() {
        let d = defs();
        let mut env = Env::new();
        let four = Expr::Powerset(Box::new(set_range(lit_int(1), lit_int(4))));
        set_enum_caps(EnumCaps {
            powerset: 3,
            ..EnumCaps::default()
        });
        assert!(
            eval(&four, &mut env, &d).is_err(),
            "cap 3 must reject a 4-element powerset"
        );
        set_enum_caps(EnumCaps {
            powerset: 4,
            ..EnumCaps::default()
        });
        assert!(
            eval(&four, &mut env, &d).is_ok(),
            "cap 4 must allow a 4-element powerset"
        );
        set_enum_caps(EnumCaps::default());
    }

    #[test]
    fn eval_arithmetic_overflow_errors() {
        let d = defs();
        let mut env = Env::new();
        let overflowing = [
            add(lit_int(i64::MAX), lit_int(1)),
            Expr::Mul(Box::new(lit_int(i64::MAX)), Box::new(lit_int(2))),
            Expr::Exp(Box::new(lit_int(2)), Box::new(lit_int(100))),
            Expr::Neg(Box::new(lit_int(i64::MIN))),
            div(lit_int(i64::MIN), lit_int(-1)),
        ];
        for expr in overflowing {
            assert!(eval(&expr, &mut env, &d).is_err());
        }
    }

    #[test]
    fn eval_exp_zero_to_zero_is_undefined() {
        let d = defs();
        let mut env = Env::new();
        let zero_zero = eval(
            &Expr::Exp(Box::new(lit_int(0)), Box::new(lit_int(0))),
            &mut env,
            &d,
        );
        assert!(zero_zero.is_err(), "0^0 must be undefined, got {zero_zero:?}");
        assert_eq!(
            eval(
                &Expr::Exp(Box::new(lit_int(0)), Box::new(lit_int(3))),
                &mut env,
                &d
            )
            .unwrap(),
            Value::Int(0)
        );
        assert_eq!(
            eval(
                &Expr::Exp(Box::new(lit_int(5)), Box::new(lit_int(0))),
                &mut env,
                &d
            )
            .unwrap(),
            Value::Int(1)
        );
    }

    #[test]
    fn eval_mod_requires_positive_divisor_while_div_allows_negative() {
        let d = defs();
        let mut env = Env::new();
        assert!(eval(&modulo(lit_int(5), lit_int(-2)), &mut env, &d).is_err());
        assert!(eval(&modulo(lit_int(-1), lit_int(-1)), &mut env, &d).is_err());
        assert!(eval(&modulo(lit_int(5), lit_int(0)), &mut env, &d).is_err());
        assert_eq!(
            eval(&modulo(lit_int(-5), lit_int(2)), &mut env, &d).unwrap(),
            Value::Int(1)
        );
        assert_eq!(
            eval(&div(lit_int(5), lit_int(-2)), &mut env, &d).unwrap(),
            Value::Int(-3)
        );
        assert_eq!(
            eval(&div(lit_int(-5), lit_int(-2)), &mut env, &d).unwrap(),
            Value::Int(2)
        );
    }

    #[test]
    fn eval_variable_lookup() {
        let d = defs();
        let mut env = Env::new();
        env.insert(var("x"), Value::Int(10));
        let result = eval(&var_expr("x"), &mut env, &d).unwrap();
        assert_eq!(result, Value::Int(10));
    }

    #[test]
    fn eval_undefined_variable() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(&var_expr("unknown"), &mut env, &d);
        assert!(result.is_err());
    }

    #[test]
    fn eval_set_enum() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(
            &set_enum(vec![lit_int(1), lit_int(2), lit_int(3)]),
            &mut env,
            &d,
        )
        .unwrap();
        let expected: BTreeSet<Value> = [Value::Int(1), Value::Int(2), Value::Int(3)].into();
        assert_eq!(result, Value::set(expected));
    }

    #[test]
    fn eval_set_range() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(&set_range(lit_int(1), lit_int(3)), &mut env, &d).unwrap();
        let expected: BTreeSet<Value> = [Value::Int(1), Value::Int(2), Value::Int(3)].into();
        assert_eq!(result, Value::set(expected));
    }

    #[test]
    fn eval_in_set() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(
            &in_set(
                lit_int(2),
                set_enum(vec![lit_int(1), lit_int(2), lit_int(3)]),
            ),
            &mut env,
            &d,
        )
        .unwrap();
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn eval_not_in_set() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(
            &in_set(lit_int(5), set_enum(vec![lit_int(1), lit_int(2)])),
            &mut env,
            &d,
        )
        .unwrap();
        assert_eq!(result, Value::Bool(false));
    }

    #[test]
    fn eval_in_int_range() {
        let d = defs();
        let mut env = Env::new();
        let result = eval(
            &in_set(lit_int(2), set_range(lit_int(1), lit_int(5))),
            &mut env,
            &d,
        )
        .unwrap();
        assert_eq!(result, Value::Bool(true));
    }

    #[test]
    fn eval_equality() {
        let d = defs();
        let mut env = Env::new();
        assert_eq!(
            eval(&eq(lit_int(1), lit_int(1)), &mut env, &d).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval(&eq(lit_int(1), lit_int(2)), &mut env, &d).unwrap(),
            Value::Bool(false)
        );
    }

    #[test]
    fn eval_conjunction() {
        let d = defs();
        let mut env = Env::new();
        assert_eq!(
            eval(&and(lit_bool(true), lit_bool(true)), &mut env, &d).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval(&and(lit_bool(true), lit_bool(false)), &mut env, &d).unwrap(),
            Value::Bool(false)
        );
    }

    #[test]
    fn eval_disjunction() {
        let d = defs();
        let mut env = Env::new();
        assert_eq!(
            eval(&or(lit_bool(false), lit_bool(true)), &mut env, &d).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval(&or(lit_bool(false), lit_bool(false)), &mut env, &d).unwrap(),
            Value::Bool(false)
        );
    }

    #[test]
    fn init_states_simple() {
        let d = defs();
        let env = Env::new();
        let vars = vec![var("x")];
        let init = eq(var_expr("x"), lit_int(0));
        let states = init_states(&init, &vars, &env, &d).unwrap();
        assert_eq!(states.len(), 1);
        assert_eq!(states[0].values, vec![Value::Int(0)]);
    }

    #[test]
    fn init_states_multiple() {
        let d = defs();
        let env = Env::new();
        let vars = vec![var("x")];
        let init = in_set(var_expr("x"), set_enum(vec![lit_int(1), lit_int(2)]));
        let states = init_states(&init, &vars, &env, &d).unwrap();
        assert_eq!(states.len(), 2);
    }

    #[test]
    fn next_states_counter() {
        let d = defs();
        let mut env = Env::new();
        let vars = vec![var("count")];
        let primed = make_primed_names(&vars);
        let current = State {
            values: vec![Value::Int(0)],
        };
        let next_expr = and(
            in_set(var_expr("count"), set_range(lit_int(0), lit_int(2))),
            eq(prime_expr("count"), add(var_expr("count"), lit_int(1))),
        );
        let successors = next_states(&next_expr, &current, &vars, &primed, &mut env, &d).unwrap();
        assert_eq!(successors.len(), 1);
        assert_eq!(successors[0].state.values, vec![Value::Int(1)]);
    }

    #[test]
    fn next_states_deadlock() {
        let d = defs();
        let mut env = Env::new();
        let vars = vec![var("count")];
        let primed = make_primed_names(&vars);
        let current = State {
            values: vec![Value::Int(3)],
        };
        let next_expr = and(
            in_set(var_expr("count"), set_range(lit_int(0), lit_int(2))),
            eq(prime_expr("count"), add(var_expr("count"), lit_int(1))),
        );
        let successors = next_states(&next_expr, &current, &vars, &primed, &mut env, &d).unwrap();
        assert_eq!(successors.len(), 0);
    }

    #[test]
    fn make_primed_names_correct() {
        let vars = vec![var("x"), var("y")];
        let primed = make_primed_names(&vars);
        assert_eq!(primed.len(), 2);
        assert_eq!(primed[0].as_ref(), "x'");
        assert_eq!(primed[1].as_ref(), "y'");
    }

    #[test]
    fn eval_if_then_else() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::If(
            Box::new(lit_bool(true)),
            Box::new(lit_int(1)),
            Box::new(lit_int(2)),
        );
        assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Int(1));

        let expr2 = Expr::If(
            Box::new(lit_bool(false)),
            Box::new(lit_int(1)),
            Box::new(lit_int(2)),
        );
        assert_eq!(eval(&expr2, &mut env, &d).unwrap(), Value::Int(2));
    }

    #[test]
    fn eval_let_binding() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::Let(
            var("x"),
            Box::new(lit_int(5)),
            Box::new(add(var_expr("x"), lit_int(1))),
        );
        assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Int(6));
    }

    #[test]
    fn eval_forall() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::Forall(
            var("x"),
            Box::new(set_enum(vec![lit_int(1), lit_int(2), lit_int(3)])),
            Box::new(Expr::Gt(Box::new(var_expr("x")), Box::new(lit_int(0)))),
        );
        assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Bool(true));
    }

    #[test]
    fn eval_exists() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::Exists(
            var("x"),
            Box::new(set_enum(vec![lit_int(1), lit_int(2), lit_int(3)])),
            Box::new(eq(var_expr("x"), lit_int(2))),
        );
        assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Bool(true));
    }

    #[test]
    fn eval_function_definition() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::FnDef(
            var("x"),
            Box::new(set_enum(vec![lit_int(1), lit_int(2)])),
            Box::new(add(var_expr("x"), lit_int(10))),
        );
        let result = eval(&expr, &mut env, &d).unwrap();
        let mut expected = std::collections::BTreeMap::new();
        expected.insert(Value::Int(1), Value::Int(11));
        expected.insert(Value::Int(2), Value::Int(12));
        assert_eq!(result, Value::func(expected));
        assert_eq!(
            result,
            Value::tuple(vec![Value::Int(11), Value::Int(12)]),
            "a function with domain 1..n is the sequence <<11, 12>>"
        );
    }

    #[test]
    fn eval_function_application() {
        let d = defs();
        let mut env = Env::new();
        let fn_def = Expr::FnDef(
            var("x"),
            Box::new(set_enum(vec![lit_int(1), lit_int(2)])),
            Box::new(add(var_expr("x"), lit_int(10))),
        );
        let app = Expr::FnApp(Box::new(fn_def), Box::new(lit_int(1)));
        assert_eq!(eval(&app, &mut env, &d).unwrap(), Value::Int(11));
    }

    #[test]
    fn eval_record_literal() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::RecordLit(vec![(var("a"), lit_int(1)), (var("b"), lit_int(2))]);
        let result = eval(&expr, &mut env, &d).unwrap();
        if let Value::Record(r) = result {
            assert_eq!(r.get(&var("a")), Some(&Value::Int(1)));
            assert_eq!(r.get(&var("b")), Some(&Value::Int(2)));
        } else {
            panic!("expected Record");
        }
    }

    #[test]
    fn eval_tuple_literal() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::TupleLit(vec![lit_int(10), lit_int(20)]);
        let result = eval(&expr, &mut env, &d).unwrap();
        assert_eq!(result, Value::tuple(vec![Value::Int(10), Value::Int(20)]));
    }

    #[test]
    fn eval_cardinality() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::Cardinality(Box::new(set_enum(vec![lit_int(1), lit_int(2), lit_int(3)])));
        assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Int(3));
    }

    #[test]
    fn eval_definition_call() {
        let mut d = defs();
        d.insert(
            var("Double"),
            (vec![var("n")], add(var_expr("n"), var_expr("n")).into()),
        );
        let mut env = Env::new();
        let expr = Expr::FnCall(var("Double"), vec![lit_int(5)]);
        assert_eq!(eval(&expr, &mut env, &d).unwrap(), Value::Int(10));
    }

    #[test]
    fn eval_division_by_zero() {
        let d = defs();
        let mut env = Env::new();
        let expr = Expr::Div(Box::new(lit_int(10)), Box::new(lit_int(0)));
        let result = eval(&expr, &mut env, &d);
        assert!(result.is_err());
    }

    #[test]
    fn state_to_env_roundtrip() {
        let vars = vec![var("x"), var("y")];
        let state = State {
            values: vec![Value::Int(1), Value::Int(2)],
        };
        let env = state_to_env(&state, &vars);
        assert_eq!(env.get(&var("x")), Some(&Value::Int(1)));
        assert_eq!(env.get(&var("y")), Some(&Value::Int(2)));
    }

    #[test]
    fn a_primed_operator_reads_every_state_variable_in_the_next_state() {
        let both = eq(
            Expr::Add(Box::new(var_expr("x")), Box::new(var_expr("y"))),
            lit_int(3),
        );
        let mut defs = Definitions::new();
        defs.insert(var("Both"), (vec![], Arc::new(both)));
        let mut env = Env::new();
        env.insert(var("x"), Value::Int(0));
        env.insert(var("y"), Value::Int(0));
        env.insert(var("x'"), Value::Int(1));
        let vars = [var("x"), var("y")];
        let error =
            with_state_vars(&vars, || eval(&prime_expr("Both"), &mut env, &defs)).unwrap_err();
        assert!(
            error.to_string().contains("y has no next-state value"),
            "y' is not bound, so Both' cannot be evaluated: {error}"
        );
        env.insert(var("y'"), Value::Int(2));
        assert_eq!(
            with_state_vars(&vars, || eval(&prime_expr("Both"), &mut env, &defs)).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            env.get(&var("x")),
            Some(&Value::Int(0)),
            "the current state is restored"
        );
    }

    #[test]
    fn enabled_is_evaluated_from_the_environment_anywhere_in_an_expression() {
        let vars = vec![var("x"), var("y")];
        let mut env = Env::new();
        env.insert(var("x"), Value::Int(0));
        env.insert(var("y"), Value::Int(0));
        let defs = Definitions::new();
        let context = EvalContext {
            state_vars: vars.clone(),
        };
        let only_x = eq(
            prime_expr("x"),
            Expr::Add(Box::new(var_expr("x")), Box::new(lit_int(1))),
        );
        let enabled = |action: Expr| Expr::EnabledOp(Box::new(action));
        let angle = |subscript: Expr| {
            enabled(Expr::DiamondAction(
                Box::new(only_x.clone()),
                Box::new(subscript),
            ))
        };
        let equiv = Expr::Equiv(Box::new(enabled(only_x.clone())), Box::new(lit_bool(true)));
        assert_eq!(
            eval_with_context(&equiv, &mut env, &defs, &context).unwrap(),
            Value::Bool(true),
            "ENABLED under <=>, of an action that leaves y unassigned"
        );
        assert_eq!(
            eval_with_context(&angle(var_expr("x")), &mut env, &defs, &context).unwrap(),
            Value::Bool(true),
            "<<A>>_x: A determines x, the only variable of the subscript"
        );
        let both = Expr::TupleLit(vec![var_expr("x"), var_expr("y")]);
        let error = eval_with_context(&angle(both), &mut env, &defs, &context).unwrap_err();
        assert!(
            error.to_string().contains("leaves y unassigned"),
            "<<A>>_<<x, y>> depends on y, which A leaves unassigned: {error}"
        );
        assert!(
            eval(&enabled(only_x), &mut env, &defs).is_err(),
            "outside eval_with_context ENABLED has no state to read"
        );
    }

    #[test]
    fn eval_operator_param_with_binder_arg_inside_function_literal() {
        let eval_test = |src: &str| {
            let full = format!(
                "---- MODULE BinderArgTest ----\nEXTENDS Integers\n\
                 Op(p) == [a \\in {{1}} |-> p][1]\n\
                 OpWhole(p) == [a \\in {{1}} |-> p]\n\
                 OpNested(p) == [a \\in {{1}} |-> [b \\in {{1}} |-> p][1]][1]\n\
                 Test == {src}\n===="
            );
            let spec = crate::parser::parse(&full).expect("parse should succeed");
            let defs = spec.definitions;
            let body = defs.get("Test").expect("Test def").1.clone();
            let mut env = Env::new();
            eval(&body, &mut env, &defs)
        };

        assert_eq!(eval_test("Op(LET b == TRUE IN b)").unwrap(), Value::Bool(true));
        assert_eq!(
            eval_test(r"Op(\E b \in {TRUE} : b)").unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval_test(r"Op([b \in {1} |-> TRUE])[1]").unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval_test(r"Op({b : b \in {1}}) = {1}").unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval_test(r"Op({b \in {1, 2} : b = 1}) = {1}").unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval_test(r"Op(CHOOSE b \in {TRUE} : b)").unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval_test(r"OpWhole(LET b == 42 IN b)[1]").unwrap(),
            Value::Int(42)
        );
        assert_eq!(
            eval_test(r"OpNested(LET b == 7 IN b)").unwrap(),
            Value::Int(7)
        );
    }

    #[test]
    fn eval_nested_higher_order_let_with_deferred_arg_terminates() {
        // Calling Op(IF Op(var0) ...) must bind `p` call-by-need rather than
        // misclassifying the LET-operator call inside the argument as a prime
        // reference and substituting into the parameterized LET body.
        let src = r#"---- MODULE NestedHOLet ----
EXTENDS Integers
VARIABLE var0
Op(p) ==
  LET Ap(G(_), v) ==
    LET Pair(u, w) == <<u, w>>
    IN Pair(G(v), p)[1]
  IN LET Id(d) == d IN Ap(Id, FALSE)
OpRec(p) ==
  LET Ap(G(_), v) ==
    LET Pair(u, w) == <<u, w>>
    IN Pair(G(v), [a |-> p, b |-> [t \in {TRUE, FALSE} |-> 1]])[1]
  IN LET Id(d) == d IN Ap(Id, FALSE)
Init == var0 = ""
Next == var0' = (IF Op(IF Op(var0) THEN "" ELSE var0) THEN "" ELSE var0)
Inv == var0 = "" /\ ~OpRec(IF OpRec(var0) THEN "" ELSE var0)
===="#;
        let mut spec = crate::parser::parse(src).expect("parse should succeed");
        let cfg = crate::config::parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv").unwrap();
        let mut domains = Env::new();
        let mut checker_config = crate::checker::CheckerConfig::default();
        crate::config::apply_config(
            &cfg,
            &mut spec,
            &mut domains,
            &mut checker_config,
            &[],
            &[],
            false,
        )
        .unwrap();
        match crate::checker::check(&spec, &domains, &checker_config) {
            crate::checker::CheckResult::Ok(stats) => assert_eq!(stats.states_explored, 1),
            other => panic!("expected Ok with 1 state, got {other:?}"),
        }
    }

    #[test]
    fn check_primed_local_wrapper_of_named_instance_operator() {
        // Priming a local wrapper `MyOp(x)'` that delegates to `H!Op(p)` parses to
        // `LET p == x' IN LET $primed == H!Op(p) IN $primed'`. `p` must be bound
        // in the outer next-state environment (where `x'` is defined) rather than
        // substituted inside `$primed`, which strips `x'` from `env`.
        let dir = std::env::temp_dir().join(format!(
            "tla_rs_primed_instance_wrapper_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create temp dir");

        let helper = "---- MODULE Helper ----\nEXTENDS Integers\nOp(p) == p + 1\nEnOp(p) == ENABLED (p = 2)\n====";
        std::fs::write(dir.join("Helper.tla"), helper).expect("write helper");

        let main = r#"---- MODULE Main ----
EXTENDS Integers
H == INSTANCE Helper
MyOp(p) == H!Op(p)
MyEn(p) == H!EnOp(p)
VARIABLE x
Init == x = 0
Next == x' = 1 /\ MyOp(x)' = 2 /\ MyEn(x + 1)' = TRUE
Inv == (LET act == (x' = 1) IN ENABLED act)
===="#;
        let spec_path = dir.join("Main.tla");
        std::fs::write(&spec_path, main).expect("write main");

        let mut spec = crate::parser::parse(main).expect("parse should succeed");
        let cfg = crate::config::parse_cfg("INIT Init\nNEXT Next\nINVARIANT Inv").unwrap();
        let mut domains = Env::new();
        let mut checker_config = crate::checker::CheckerConfig {
            spec_path: Some(spec_path),
            ..Default::default()
        };
        crate::config::apply_config(
            &cfg,
            &mut spec,
            &mut domains,
            &mut checker_config,
            &[],
            &[],
            false,
        )
        .unwrap();
        let res = crate::checker::check(&spec, &domains, &checker_config);
        let _ = std::fs::remove_dir_all(&dir);
        match res {
            crate::checker::CheckResult::Ok(stats) => assert_eq!(stats.states_explored, 2),
            other => panic!("expected Ok with 2 states, got {other:?}"),
        }
    }

    #[test]
    fn eval_lazy_function_literals_in_records_tuples_and_projections() {
        let parse_expr = |src: &str| {
            let full = format!(
                "---- MODULE LazyFnTest ----\nEXTENDS Integers, Sequences, TLC\n\
                 F == [k \\in {{1}} |-> 1 \\div 0]\n\
                 Test == {src}\n===="
            );
            let spec = crate::parser::parse(&full).expect("parse should succeed");
            let defs = spec.definitions;
            let body = defs.get("Test").expect("Test def").1.clone();
            (defs, body)
        };

        // Unused function literal inside record (Bug1LazyFuncInRecord)
        let mut env = Env::new();
        let (defs, body) = parse_expr(
            r#"[a |-> [k \in {1} |-> [m \in {1} |-> m][2]], b |-> FALSE]["b"] => FALSE"#,
        );
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        // Eager non-function expression in unused record field still errors (matching TLC)
        let (defs, body) = parse_expr(r#"[a |-> 1 \div 0, b |-> TRUE]["b"]"#);
        assert!(eval(&body, &mut env, &defs).is_err());

        // Bad domain of function literal in unused record field still errors (matching TLC)
        let (defs, body) = parse_expr(r#"[a |-> [k \in (1 \div 0) |-> 0], b |-> TRUE]["b"]"#);
        assert!(eval(&body, &mut env, &defs).is_err());

        // Tuple projection skipping lazy function literal
        let (defs, body) = parse_expr(r#"<<[k \in {1} |-> 1 \div 0], TRUE>>[2]"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        // Chained projection into lazy function literal applied only at safe key
        let (defs, body) =
            parse_expr(r#"([a |-> [k \in {1, 2} |-> IF k = 1 THEN 10 ELSE 1 \div 0]]["a"])[1]"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Int(10));

        // Curried function literal applied only at safe keys
        let (defs, body) = parse_expr(
            r#"([a \in {1, 2} |-> [b \in {1, 2} |-> IF b = 1 THEN 10 ELSE 1 \div 0]])[1][1]"#,
        );
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Int(10));

        // LET binding and parameterized LET returning records with lazy function literals
        let (defs, body) =
            parse_expr(r#"LET r == [a |-> [k \in {1} |-> 1 \div 0], b |-> TRUE] IN r["b"]"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        let (defs, body) = parse_expr(r#"LET r == [a |-> F, b |-> TRUE] IN r["b"]"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        let (defs, body) = parse_expr(
            r#"LET G(v) == [a |-> [k \in {1} |-> 1 \div 0], b |-> v] IN G(TRUE)["b"]"#,
        );
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        // EXCEPT over records containing lazy function literals, including @[1]
        let (defs, body) = parse_expr(
            r#"[[a |-> [k \in {1} |-> 1 \div 0], b |-> TRUE] EXCEPT !.a = 0]["a"] = 0"#,
        );
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        let (defs, body) = parse_expr(
            r#"[[a |-> [k \in {1, 2} |-> IF k = 1 THEN 10 ELSE 1 \div 0], b |-> TRUE] EXCEPT !.a = @[1]]["a"]"#,
        );
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Int(10));

        // Sequence operations preserving lazy function elements
        let (defs, body) = parse_expr(r#"Tail(<<[k \in {1} |-> 1 \div 0], TRUE>>)[1]"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        let (defs, body) = parse_expr(r#"Append(<<[k \in {1} |-> 1 \div 0]>>, TRUE)[2]"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        let (defs, body) = parse_expr(r#"SubSeq(<<[k \in {1} |-> 1 \div 0], TRUE>>, 2, 2)[1]"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));

        let (defs, body) = parse_expr(r#"Head(<<TRUE, [k \in {1} |-> 1 \div 0]>>)"#);
        assert_eq!(eval(&body, &mut env, &defs).unwrap(), Value::Bool(true));
    }

    #[test]
    fn eval_recursive_function_with_let_and_record_projection_memoizes_linearly() {
        // Without preserving RecursiveFunction pointer identity across PartialValue
        // projections and call-by-need LET evaluation, this took O(2^N).
        let src = r#"---- MODULE RecFunLetMemo ----
EXTENDS Integers, Sequences
IntIsEvenFun(n) ==
    LET parity[k \in 0..50] ==
            IF k = 0 THEN [even |-> TRUE, odd |-> FALSE]
            ELSE LET p == parity[k - 1] IN [even |-> p.odd, odd |-> p.even]
    IN parity[n].even
ViaTuple(n) ==
    LET parity[k \in 0..50] ==
            IF k = 0 THEN [even |-> TRUE, odd |-> FALSE]
            ELSE LET p == parity[k - 1] IN [even |-> p.odd, odd |-> p.even]
    IN Head(<<parity, 0>>)[n].even
Test50 == IntIsEvenFun(50)
Test49 == IntIsEvenFun(49)
TestViaTuple == ViaTuple(50)
===="#;
        let spec = crate::parser::parse(src).expect("parse should succeed");
        let defs = spec.definitions;
        assert_eq!(
            eval(&defs.get("Test50").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval(&defs.get("Test49").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            eval(&defs.get("TestViaTuple").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Bool(true)
        );
    }

    #[test]
    fn eval_any_as_user_operator_and_tlc_builtin_membership() {
        // User-defined parameterized Any(S) (as in RecursionTLC.tla)
        let rec_src = r#"---- MODULE UserAnyOp ----
EXTENDS Integers
Any(S) == CHOOSE x \in S : TRUE
RECURSIVE SetSum(_)
SetSum(S) == IF S = {} THEN 0 ELSE LET x == Any(S) IN x + SetSum(S \ {x})
Test == SetSum({1, 2, 3, 4})
===="#;
        let spec = crate::parser::parse(rec_src).expect("Any(S) should parse as identifier");
        let defs = spec.definitions;
        let body = defs.get("Test").expect("Test").1.clone();
        assert_eq!(eval(&body, &mut Env::new(), &defs).unwrap(), Value::Int(10));

        // User-defined 0-arg Any shadows built-in TLC Any
        let shadow_src = r#"---- MODULE UserAnyVal ----
EXTENDS Integers, TLC
Any == {1, 2}
TestIn == 1 \in Any
TestOut == 3 \in Any
TestLet == LET Any == 42 IN Any
===="#;
        let spec = crate::parser::parse(shadow_src).expect("Any == {1, 2} should parse");
        let defs = spec.definitions;
        assert_eq!(
            eval(&defs.get("TestIn").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval(&defs.get("TestOut").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Bool(false)
        );
        assert_eq!(
            eval(&defs.get("TestLet").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Int(42)
        );

        // Unbound TLC!Any still works as universal membership set and errors if evaluated directly
        let builtin_src = r#"---- MODULE BuiltinAny ----
EXTENDS Integers, Sequences, TLC
TestIn == 42 \in Any
TestSeq == <<1, "a">> \in Seq(Any)
TestDirect == Any
===="#;
        let spec = crate::parser::parse(builtin_src).expect("builtin Any should parse");
        let defs = spec.definitions;
        assert_eq!(
            eval(&defs.get("TestIn").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Bool(true)
        );
        assert_eq!(
            eval(&defs.get("TestSeq").unwrap().1, &mut Env::new(), &defs).unwrap(),
            Value::Bool(true)
        );
        assert!(eval(&defs.get("TestDirect").unwrap().1, &mut Env::new(), &defs).is_err());
    }
}
