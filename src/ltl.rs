//! Temporal formulas in negation normal form, the input of the tableau.
//!
//! A formula is built from atoms (state predicates, and `[A]_v` steps evaluated on a
//! transition), `/\`, `\/`, `[]` and `<>`, with negation only on atoms. Everything
//! else a TLA+ property can say is rewritten into that shape while it is built:
//! `~>`, `=>`, `<=>` and `IF` over temporal formulas, `<<A>>_v` as the negation of
//! `[~A]_v`, `WF_v(A)` as `[]<>~ENABLED <<A>>_v \/ []<><<A>>_v` and `SF_v(A)` as
//! `<>[]~ENABLED <<A>>_v \/ []<><<A>>_v`, and `\A x \in S` / `\E x \in S` as the
//! conjunction / disjunction of the instances over a constant `S`. A state predicate
//! may use `ENABLED`.

use crate::ast::{Expr, Value, has_temporal_operator};
use crate::eval::{Definitions, contains_free_prime_ref};

/// What an atom constrains: a state predicate holds at a position of a behavior, a
/// step `[A]_v` holds on the transition from that position to the next.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Atom {
    State(Expr),
    Step { action: Expr, subscript: Expr },
}

#[derive(Debug, Clone, Default)]
pub struct AtomTable {
    atoms: Vec<Atom>,
}

impl AtomTable {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn atoms(&self) -> &[Atom] {
        &self.atoms
    }

    #[cfg(test)]
    pub(crate) fn intern_for_test(&mut self, atom: Atom) -> usize {
        self.intern(atom)
    }

    fn intern(&mut self, atom: Atom) -> usize {
        match self.atoms.iter().position(|known| *known == atom) {
            Some(index) => index,
            None => {
                self.atoms.push(atom);
                self.atoms.len() - 1
            }
        }
    }
}

/// A literal: atom `atom` holds (`positive`) or does not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Literal {
    pub atom: usize,
    pub positive: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Ltl {
    True,
    False,
    Literal(Literal),
    And(Vec<Ltl>),
    Or(Vec<Ltl>),
    Always(Box<Ltl>),
    Eventually(Box<Ltl>),
}

fn collapse_always(inner: Ltl) -> Ltl {
    match inner {
        Ltl::Always(f) => Ltl::Always(f),
        Ltl::Eventually(box_inner) => match *box_inner {
            Ltl::Always(f) => Ltl::Eventually(Box::new(Ltl::Always(f))),
            other => Ltl::Always(Box::new(Ltl::Eventually(Box::new(other)))),
        },
        other => Ltl::Always(Box::new(other)),
    }
}

fn collapse_eventually(inner: Ltl) -> Ltl {
    match inner {
        Ltl::Eventually(f) => Ltl::Eventually(f),
        Ltl::Always(box_inner) => match *box_inner {
            Ltl::Eventually(f) => Ltl::Always(Box::new(Ltl::Eventually(f))),
            other => Ltl::Eventually(Box::new(Ltl::Always(Box::new(other)))),
        },
        other => Ltl::Eventually(Box::new(other)),
    }
}

/// Remove `Expr::LabeledAction` annotations recursively so syntactically
/// identical state/step atoms with different labels intern to the same atom.
fn strip_labels(expr: &Expr) -> Expr {
    let b = |e: &Expr| Box::new(strip_labels(e));
    match expr {
        Expr::LabeledAction(_, inner) => strip_labels(inner),
        Expr::Lit(_)
        | Expr::BigInt(_)
        | Expr::Unparsed(_)
        | Expr::Var(_)
        | Expr::Prime(_)
        | Expr::OldValue
        | Expr::JavaTime
        | Expr::SystemTime
        | Expr::Any
        | Expr::EmptyBag
        | Expr::Unchanged(_) => expr.clone(),
        Expr::Not(e) => Expr::Not(b(e)),
        Expr::Neg(e) => Expr::Neg(b(e)),
        Expr::TransitiveClosure(e) => Expr::TransitiveClosure(b(e)),
        Expr::ReflexiveTransitiveClosure(e) => Expr::ReflexiveTransitiveClosure(b(e)),
        Expr::Powerset(e) => Expr::Powerset(b(e)),
        Expr::Cardinality(e) => Expr::Cardinality(b(e)),
        Expr::IsFiniteSet(e) => Expr::IsFiniteSet(b(e)),
        Expr::BigUnion(e) => Expr::BigUnion(b(e)),
        Expr::Domain(e) => Expr::Domain(b(e)),
        Expr::Len(e) => Expr::Len(b(e)),
        Expr::Head(e) => Expr::Head(b(e)),
        Expr::Tail(e) => Expr::Tail(b(e)),
        Expr::SeqSet(e) => Expr::SeqSet(b(e)),
        Expr::PrintT(e) => Expr::PrintT(b(e)),
        Expr::Permutations(e) => Expr::Permutations(b(e)),
        Expr::TLCToString(e) => Expr::TLCToString(b(e)),
        Expr::RandomElement(e) => Expr::RandomElement(b(e)),
        Expr::TLCGet(e) => Expr::TLCGet(b(e)),
        Expr::TLCEval(e) => Expr::TLCEval(b(e)),
        Expr::IsABag(e) => Expr::IsABag(b(e)),
        Expr::BagToSet(e) => Expr::BagToSet(b(e)),
        Expr::SetToBag(e) => Expr::SetToBag(b(e)),
        Expr::BagUnion(e) => Expr::BagUnion(b(e)),
        Expr::SubBag(e) => Expr::SubBag(b(e)),
        Expr::BagCardinality(e) => Expr::BagCardinality(b(e)),
        Expr::Always(e) => Expr::Always(b(e)),
        Expr::Eventually(e) => Expr::Eventually(b(e)),
        Expr::EnabledOp(e) => Expr::EnabledOp(b(e)),
        Expr::And(l, r) => Expr::And(b(l), b(r)),
        Expr::Or(l, r) => Expr::Or(b(l), b(r)),
        Expr::Implies(l, r) => Expr::Implies(b(l), b(r)),
        Expr::Equiv(l, r) => Expr::Equiv(b(l), b(r)),
        Expr::Eq(l, r) => Expr::Eq(b(l), b(r)),
        Expr::Neq(l, r) => Expr::Neq(b(l), b(r)),
        Expr::In(l, r) => Expr::In(b(l), b(r)),
        Expr::NotIn(l, r) => Expr::NotIn(b(l), b(r)),
        Expr::Add(l, r) => Expr::Add(b(l), b(r)),
        Expr::Sub(l, r) => Expr::Sub(b(l), b(r)),
        Expr::Mul(l, r) => Expr::Mul(b(l), b(r)),
        Expr::Div(l, r) => Expr::Div(b(l), b(r)),
        Expr::Mod(l, r) => Expr::Mod(b(l), b(r)),
        Expr::Exp(l, r) => Expr::Exp(b(l), b(r)),
        Expr::BitwiseAnd(l, r) => Expr::BitwiseAnd(b(l), b(r)),
        Expr::ActionCompose(l, r) => Expr::ActionCompose(b(l), b(r)),
        Expr::Lt(l, r) => Expr::Lt(b(l), b(r)),
        Expr::Le(l, r) => Expr::Le(b(l), b(r)),
        Expr::Gt(l, r) => Expr::Gt(b(l), b(r)),
        Expr::Ge(l, r) => Expr::Ge(b(l), b(r)),
        Expr::SetRange(l, r) => Expr::SetRange(b(l), b(r)),
        Expr::Union(l, r) => Expr::Union(b(l), b(r)),
        Expr::Intersect(l, r) => Expr::Intersect(b(l), b(r)),
        Expr::SetMinus(l, r) => Expr::SetMinus(b(l), b(r)),
        Expr::Subset(l, r) => Expr::Subset(b(l), b(r)),
        Expr::ProperSubset(l, r) => Expr::ProperSubset(b(l), b(r)),
        Expr::FnApp(l, r) => Expr::FnApp(b(l), b(r)),
        Expr::FnMerge(l, r) => Expr::FnMerge(b(l), b(r)),
        Expr::SingleFn(l, r) => Expr::SingleFn(b(l), b(r)),
        Expr::FunctionSet(l, r) => Expr::FunctionSet(b(l), b(r)),
        Expr::Append(l, r) => Expr::Append(b(l), b(r)),
        Expr::Concat(l, r) => Expr::Concat(b(l), b(r)),
        Expr::SelectSeq(l, r) => Expr::SelectSeq(b(l), b(r)),
        Expr::Print(l, r) => Expr::Print(b(l), b(r)),
        Expr::Assert(l, r) => Expr::Assert(b(l), b(r)),
        Expr::SortSeq(l, r) => Expr::SortSeq(b(l), b(r)),
        Expr::TLCSet(l, r) => Expr::TLCSet(b(l), b(r)),
        Expr::BagIn(l, r) => Expr::BagIn(b(l), b(r)),
        Expr::BagAdd(l, r) => Expr::BagAdd(b(l), b(r)),
        Expr::BagSub(l, r) => Expr::BagSub(b(l), b(r)),
        Expr::SqSubseteq(l, r) => Expr::SqSubseteq(b(l), b(r)),
        Expr::BagOfAll(l, r) => Expr::BagOfAll(b(l), b(r)),
        Expr::CopiesIn(l, r) => Expr::CopiesIn(b(l), b(r)),
        Expr::LeadsTo(l, r) => Expr::LeadsTo(b(l), b(r)),
        Expr::WeakFairness(l, r) => Expr::WeakFairness(b(l), b(r)),
        Expr::StrongFairness(l, r) => Expr::StrongFairness(b(l), b(r)),
        Expr::BoxAction(l, r) => Expr::BoxAction(b(l), b(r)),
        Expr::DiamondAction(l, r) => Expr::DiamondAction(b(l), b(r)),
        Expr::If(c, t, e) => Expr::If(b(c), b(t), b(e)),
        Expr::SubSeq(s, a, c) => Expr::SubSeq(b(s), b(a), b(c)),
        Expr::SetFilter(v, d, p) => Expr::SetFilter(v.clone(), b(d), b(p)),
        Expr::SetMap(v, d, body) => Expr::SetMap(v.clone(), b(d), b(body)),
        Expr::Exists(v, d, body) => Expr::Exists(v.clone(), b(d), b(body)),
        Expr::Forall(v, d, body) => Expr::Forall(v.clone(), b(d), b(body)),
        Expr::Choose(v, d, body) => Expr::Choose(v.clone(), b(d), b(body)),
        Expr::ChooseUnbounded(v, body) => Expr::ChooseUnbounded(v.clone(), b(body)),
        Expr::FnDef(v, d, body) => Expr::FnDef(v.clone(), b(d), b(body)),
        Expr::Let(v, bind, body) => Expr::Let(v.clone(), b(bind), b(body)),
        Expr::CustomOp(op, l, r) => Expr::CustomOp(op.clone(), b(l), b(r)),
        Expr::FnCall(n, args) => Expr::FnCall(n.clone(), args.iter().map(strip_labels).collect()),
        Expr::Lambda(ps, body) => Expr::Lambda(ps.clone(), b(body)),
        Expr::QualifiedCall(inst, op, args) => Expr::QualifiedCall(
            b(inst),
            op.clone(),
            args.iter().map(strip_labels).collect(),
        ),
        Expr::SetEnum(es) => Expr::SetEnum(es.iter().map(strip_labels).collect()),
        Expr::Cartesian(es) => Expr::Cartesian(es.iter().map(strip_labels).collect()),
        Expr::TupleLit(es) => Expr::TupleLit(es.iter().map(strip_labels).collect()),
        Expr::RecordLit(fs) => {
            Expr::RecordLit(fs.iter().map(|(k, v)| (k.clone(), strip_labels(v))).collect())
        }
        Expr::RecordSet(fs) => {
            Expr::RecordSet(fs.iter().map(|(k, v)| (k.clone(), strip_labels(v))).collect())
        }
        Expr::RecordAccess(r, f) => Expr::RecordAccess(b(r), f.clone()),
        Expr::TupleAccess(t, i) => Expr::TupleAccess(b(t), *i),
        Expr::Case(bs) => Expr::Case(
            bs.iter()
                .map(|(c, r)| (strip_labels(c), strip_labels(r)))
                .collect(),
        ),
        Expr::Except(base, updates) => Expr::Except(
            b(base),
            updates
                .iter()
                .map(|(ks, v)| (ks.iter().map(strip_labels).collect(), strip_labels(v)))
                .collect(),
        ),
    }
}

/// Evaluates the set a quantifier ranges over; it must not depend on the state.
pub type DomainEval<'a> = dyn FnMut(&Expr) -> Result<Vec<Value>, String> + 'a;

pub struct Builder<'a, 'b> {
    pub atoms: &'a mut AtomTable,
    pub defs: &'a Definitions,
    pub domain: &'a mut DomainEval<'b>,
}

impl Builder<'_, '_> {
    /// `expr` (or its negation when `positive` is false) in negation normal form.
    pub fn build(&mut self, expr: &Expr, positive: bool) -> Result<Ltl, String> {
        if !has_temporal_operator(expr) {
            return self.state(expr, positive);
        }
        let dual = |positive: bool, conj: Vec<Ltl>| {
            if positive {
                Ltl::And(conj)
            } else {
                Ltl::Or(conj)
            }
        };
        match expr {
            Expr::Not(inner) => self.build(inner, !positive),
            Expr::And(l, r) => Ok(dual(
                positive,
                vec![self.build(l, positive)?, self.build(r, positive)?],
            )),
            Expr::Or(l, r) => Ok(dual(
                !positive,
                vec![self.build(l, positive)?, self.build(r, positive)?],
            )),
            Expr::Implies(l, r) => Ok(dual(
                !positive,
                vec![self.build(l, !positive)?, self.build(r, positive)?],
            )),
            Expr::Equiv(l, r) => {
                let (l_true, l_false) = (self.build(l, true)?, self.build(l, false)?);
                let (r_true, r_false) = (self.build(r, true)?, self.build(r, false)?);
                let (same, differ) = (
                    Ltl::Or(vec![
                        Ltl::And(vec![l_true.clone(), r_true.clone()]),
                        Ltl::And(vec![l_false.clone(), r_false.clone()]),
                    ]),
                    Ltl::Or(vec![
                        Ltl::And(vec![l_true, r_false]),
                        Ltl::And(vec![l_false, r_true]),
                    ]),
                );
                Ok(if positive { same } else { differ })
            }
            Expr::If(cond, then_branch, else_branch) => {
                if has_temporal_operator(cond) {
                    return Err("an IF condition must not be a temporal formula".to_string());
                }
                let branch = |this: &mut Self, taken: bool, branch: &Expr| -> Result<Ltl, String> {
                    Ok(Ltl::And(vec![
                        this.state(cond, taken)?,
                        this.build(branch, positive)?,
                    ]))
                };
                Ok(Ltl::Or(vec![
                    branch(self, true, then_branch)?,
                    branch(self, false, else_branch)?,
                ]))
            }
            Expr::Always(inner) => {
                let inner = self.build(inner, positive)?;
                Ok(if positive {
                    collapse_always(inner)
                } else {
                    collapse_eventually(inner)
                })
            }
            Expr::Eventually(inner) => {
                let inner = self.build(inner, positive)?;
                Ok(if positive {
                    collapse_eventually(inner)
                } else {
                    collapse_always(inner)
                })
            }
            Expr::LeadsTo(p, q) => {
                let expanded = Expr::Always(Box::new(Expr::Implies(
                    p.clone(),
                    Box::new(Expr::Eventually(q.clone())),
                )));
                self.build(&expanded, positive)
            }
            Expr::BoxAction(action, subscript) => {
                let step = self.step(action, subscript, positive)?;
                Ok(if positive {
                    Ltl::Always(Box::new(step))
                } else {
                    Ltl::Eventually(Box::new(step))
                })
            }
            Expr::DiamondAction(action, subscript) => {
                let negated = Expr::Not(action.clone());
                self.step(&negated, subscript, !positive)
            }
            Expr::Forall(var, domain, body) | Expr::Exists(var, domain, body) => {
                let universal = matches!(expr, Expr::Forall(..));
                let mut instances = Vec::new();
                for element in (self.domain)(domain)? {
                    let subs = [(var.clone(), Expr::Lit(element))];
                    let concrete = crate::substitution::substitute_expr(body, &subs);
                    instances.push(self.build(&concrete, positive)?);
                }
                Ok(dual(universal == positive, instances))
            }
            Expr::WeakFairness(subscript, action) | Expr::StrongFairness(subscript, action) => {
                let step = Expr::DiamondAction(action.clone(), subscript.clone());
                let disabled = Expr::Not(Box::new(Expr::EnabledOp(Box::new(step.clone()))));
                let often = |f: Expr| Expr::Always(Box::new(Expr::Eventually(Box::new(f))));
                let unless_taken = if matches!(expr, Expr::WeakFairness(..)) {
                    often(disabled)
                } else {
                    Expr::Eventually(Box::new(Expr::Always(Box::new(disabled))))
                };
                self.build(
                    &Expr::Or(Box::new(unless_taken), Box::new(often(step))),
                    positive,
                )
            }
            Expr::LabeledAction(_, inner) => self.build(inner, positive),
            _ => Err(format!("unsupported temporal formula: {expr:?}")),
        }
    }

    fn state(&mut self, expr: &Expr, positive: bool) -> Result<Ltl, String> {
        if let Expr::Lit(Value::Bool(value)) = expr {
            return Ok(if *value == positive {
                Ltl::True
            } else {
                Ltl::False
            });
        }
        self.reject_run_dependent(expr)?;
        if contains_free_prime_ref(expr, self.defs) {
            return Err(
                "an action formula must appear as `[][A]_v` or `<<A>>_v` in a temporal formula"
                    .to_string(),
            );
        }
        let atom = self.atoms.intern(Atom::State(strip_labels(expr)));
        Ok(Ltl::Literal(Literal { atom, positive }))
    }

    fn reject_run_dependent(&self, expr: &Expr) -> Result<(), String> {
        if crate::eval::uses_run_dependent_builtin(expr, self.defs) {
            return Err(
                "TLCGet, RandomElement and the time built-ins are not supported in a temporal \
                 formula: their value depends on the run, not on the state"
                    .to_string(),
            );
        }
        Ok(())
    }

    fn step(&mut self, action: &Expr, subscript: &Expr, positive: bool) -> Result<Ltl, String> {
        self.reject_run_dependent(action)?;
        self.reject_run_dependent(subscript)?;
        let atom = self.atoms.intern(Atom::Step {
            action: strip_labels(action),
            subscript: strip_labels(subscript),
        });
        Ok(Ltl::Literal(Literal { atom, positive }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::Env;
    use crate::eval::eval;
    use crate::parser::parse_expr;

    fn build(source: &str, positive: bool) -> Result<(Ltl, AtomTable), String> {
        let expr = parse_expr(source).map_err(|e| e.message)?;
        let defs = Definitions::new();
        let mut atoms = AtomTable::new();
        let mut domain = |set: &Expr| match eval(set, &mut Env::new(), &defs) {
            Ok(Value::Set(elements)) => Ok(elements.iter().cloned().collect()),
            other => Err(format!("not a set: {other:?}")),
        };
        let formula = Builder {
            atoms: &mut atoms,
            defs: &defs,
            domain: &mut domain,
        }
        .build(&expr, positive)?;
        Ok((formula, atoms))
    }

    fn literal(atom: usize, positive: bool) -> Ltl {
        Ltl::Literal(Literal { atom, positive })
    }

    fn state_atom(atoms: &AtomTable, index: usize) -> String {
        match &atoms.atoms()[index] {
            Atom::State(expr) => format!("{expr:?}"),
            Atom::Step { .. } => panic!("atom {index} is a step"),
        }
    }

    #[test]
    fn negation_is_pushed_to_the_atoms() {
        let (formula, atoms) = build("~<>(x = 1)", true).unwrap();
        assert_eq!(formula, Ltl::Always(Box::new(literal(0, false))));
        assert!(state_atom(&atoms, 0).contains("Eq"));
        let (negated, _) = build("[]<>(x = 1)", false).unwrap();
        assert_eq!(
            negated,
            Ltl::Eventually(Box::new(Ltl::Always(Box::new(literal(0, false)))))
        );
    }

    #[test]
    fn leads_to_expands_to_always_implies_eventually() {
        let (formula, _) = build("(x = 0) ~> (x = 1)", true).unwrap();
        assert_eq!(
            formula,
            Ltl::Always(Box::new(Ltl::Or(vec![
                literal(0, false),
                Ltl::Eventually(Box::new(literal(1, true))),
            ])))
        );
    }

    #[test]
    fn quantifiers_expand_over_their_domain() {
        let (forall, atoms) = build("\\A i \\in {1, 2} : <>(x = i)", true).unwrap();
        assert_eq!(
            forall,
            Ltl::And(vec![
                Ltl::Eventually(Box::new(literal(0, true))),
                Ltl::Eventually(Box::new(literal(1, true))),
            ])
        );
        assert_eq!(atoms.atoms().len(), 2, "one atom per instance");
        let (exists, _) = build("\\E i \\in {1, 2} : <>(x = i)", false).unwrap();
        assert!(
            matches!(exists, Ltl::And(ref parts) if parts.len() == 2),
            "~\\E is the conjunction of the negated instances: {exists:?}"
        );
    }

    #[test]
    fn box_and_diamond_actions_become_step_literals() {
        let (boxed, atoms) = build("[][x' > x]_x", true).unwrap();
        assert_eq!(boxed, Ltl::Always(Box::new(literal(0, true))));
        assert!(matches!(atoms.atoms()[0], Atom::Step { .. }));
        let (negated, _) = build("[][x' > x]_x", false).unwrap();
        assert_eq!(negated, Ltl::Eventually(Box::new(literal(0, false))));
        let (diamond, atoms) = build("[]<><<x' > x>>_x", true).unwrap();
        assert_eq!(
            diamond,
            Ltl::Always(Box::new(Ltl::Eventually(Box::new(literal(0, false))))),
            "<<A>>_v is the negation of [~A]_v"
        );
        assert!(matches!(
            &atoms.atoms()[0],
            Atom::Step {
                action: Expr::Not(_),
                ..
            }
        ));
    }

    #[test]
    fn if_over_temporal_branches_splits_on_its_condition() {
        let (formula, _) = build("IF y = 0 THEN [](x = 1) ELSE <>(x = 2)", true).unwrap();
        assert_eq!(
            formula,
            Ltl::Or(vec![
                Ltl::And(vec![
                    literal(0, true),
                    Ltl::Always(Box::new(literal(1, true)))
                ]),
                Ltl::And(vec![
                    literal(0, false),
                    Ltl::Eventually(Box::new(literal(2, true)))
                ]),
            ])
        );
    }

    #[test]
    fn constants_fold_and_bare_actions_are_rejected() {
        let (formula, atoms) = build("[](TRUE) /\\ <>(FALSE)", true).unwrap();
        assert_eq!(
            formula,
            Ltl::And(vec![
                Ltl::Always(Box::new(Ltl::True)),
                Ltl::Eventually(Box::new(Ltl::False)),
            ])
        );
        assert!(atoms.atoms().is_empty());
        let error = build("<>(x' = x + 1)", true).unwrap_err();
        assert!(error.contains("[][A]_v"), "{error}");
    }

    #[test]
    fn fairness_expands_into_enabledness_and_occurrence() {
        let always_eventually = |f: Ltl| Ltl::Always(Box::new(Ltl::Eventually(Box::new(f))));
        let eventually_always = |f: Ltl| Ltl::Eventually(Box::new(Ltl::Always(Box::new(f))));
        let (weak, atoms) = build("WF_x(x' > x)", true).unwrap();
        assert_eq!(
            weak,
            Ltl::Or(vec![
                always_eventually(literal(0, true)),
                always_eventually(literal(1, false)),
            ])
        );
        assert!(state_atom(&atoms, 0).starts_with("Not(EnabledOp(DiamondAction("));
        assert!(matches!(
            &atoms.atoms()[1],
            Atom::Step {
                action: Expr::Not(_),
                ..
            }
        ));
        let (strong, _) = build("SF_x(x' > x)", true).unwrap();
        assert_eq!(
            strong,
            Ltl::Or(vec![
                eventually_always(literal(0, true)),
                always_eventually(literal(1, false)),
            ])
        );
        let (violated, _) = build("WF_x(x' > x)", false).unwrap();
        assert_eq!(
            violated,
            Ltl::And(vec![
                eventually_always(literal(0, false)),
                eventually_always(literal(1, true)),
            ]),
            "~WF: eventually always enabled, eventually never taken"
        );
    }

    #[test]
    fn primes_bound_by_enabled_make_a_state_predicate() {
        let (formula, atoms) = build("[]<>ENABLED (x' > x)", true).unwrap();
        assert_eq!(
            formula,
            Ltl::Always(Box::new(Ltl::Eventually(Box::new(literal(0, true)))))
        );
        assert!(state_atom(&atoms, 0).starts_with("EnabledOp("));
        let error = build("<>(ENABLED (x' = 1) /\\ x' = x)", true).unwrap_err();
        assert!(
            error.contains("[][A]_v"),
            "a prime outside ENABLED: {error}"
        );
    }

    #[test]
    fn idempotent_modalities_and_labeled_atoms_collapse() {
        let (formula, atoms) = build(
            "([][]((l1 :: 1) * step >= 1) \\/ [][]((l2 :: 1) * step >= 1)) /\\ <>([][]((l3 :: 1) * step >= 1))",
            false,
        )
        .unwrap();
        assert_eq!(
            atoms.atoms().len(),
            1,
            "labeled atoms differing only in label names must intern to one atom: {:?}",
            atoms.atoms()
        );
        // ~([][]p) collapses to <>~p (not <><>~p), and ~(<>[][]p) collapses to []<>~p
        assert_eq!(
            formula,
            Ltl::Or(vec![
                Ltl::And(vec![
                    Ltl::Eventually(Box::new(literal(0, false))),
                    Ltl::Eventually(Box::new(literal(0, false))),
                ]),
                Ltl::Always(Box::new(Ltl::Eventually(Box::new(literal(0, false))))),
            ])
        );

        let (f1, _) = build("[]<>[] (x = 1)", true).unwrap();
        assert_eq!(
            f1,
            Ltl::Eventually(Box::new(Ltl::Always(Box::new(literal(0, true)))))
        );
        let (f2, _) = build("<>[]<> (x = 1)", true).unwrap();
        assert_eq!(
            f2,
            Ltl::Always(Box::new(Ltl::Eventually(Box::new(literal(0, true)))))
        );
    }
}
