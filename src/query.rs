use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum CompareOp {
    Eq,
    Ne,
    Lt,
    LtEq,
    Gt,
    GtEq,
    Between,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Predicate {
    Bool {
        column: String,
        value: bool,
    },
    Int {
        column: String,
        op: CompareOp,
        value: u64,
        high: Option<u64>,
    },
    SignedInt {
        column: String,
        op: CompareOp,
        value: i64,
        high: Option<i64>,
    },
    String {
        column: String,
        op: CompareOp,
        value: String,
        high: Option<String>,
    },
    StringPrefix {
        column: String,
        prefix: String,
        negated: bool,
    },
}

impl Predicate {
    pub fn column(&self) -> &str {
        match self {
            Predicate::Bool { column, .. }
            | Predicate::Int { column, .. }
            | Predicate::SignedInt { column, .. }
            | Predicate::String { column, .. }
            | Predicate::StringPrefix { column, .. } => column,
        }
    }

    pub fn is_bool(&self) -> bool {
        matches!(self, Predicate::Bool { .. })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Filter {
    Pred(Predicate),
    And(Vec<Filter>),
    Or(Vec<Filter>),
    Not(Box<Filter>),
}

impl Filter {
    pub fn and(filters: Vec<Filter>) -> Self {
        Filter::And(filters)
    }

    pub fn or(filters: Vec<Filter>) -> Self {
        Filter::Or(filters)
    }

    pub fn not(filter: Filter) -> Self {
        Filter::Not(Box::new(filter))
    }

    /// If this filter is a flat conjunction of atomic predicates, return them.
    pub fn as_conjunction(&self) -> Option<Vec<&Predicate>> {
        match self {
            Filter::Pred(p) => Some(vec![p]),
            Filter::And(children) => {
                let mut out = Vec::with_capacity(children.len());
                for c in children {
                    match c {
                        Filter::Pred(p) => out.push(p),
                        _ => return None,
                    }
                }
                Some(out)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Aggregation {
    Count,
    Sum(String),
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Query {
    pub name: String,
    pub filter: Filter,
    pub agg: Aggregation,
}

impl Query {
    pub fn new(name: impl Into<String>, filter: Filter, agg: Aggregation) -> Self {
        Self {
            name: name.into(),
            filter,
            agg,
        }
    }
}

/// Ergonomic column predicate builders.
pub struct ColRef(String);

pub fn col(name: impl Into<String>) -> ColRef {
    ColRef(name.into())
}

impl ColRef {
    pub fn is_true(self) -> Filter {
        Filter::Pred(Predicate::Bool {
            column: self.0,
            value: true,
        })
    }

    pub fn is_false(self) -> Filter {
        Filter::Pred(Predicate::Bool {
            column: self.0,
            value: false,
        })
    }

    pub fn eq(self, value: u64) -> Filter {
        Filter::Pred(Predicate::Int {
            column: self.0,
            op: CompareOp::Eq,
            value,
            high: None,
        })
    }

    pub fn ne(self, value: u64) -> Filter {
        Filter::Pred(Predicate::Int {
            column: self.0,
            op: CompareOp::Ne,
            value,
            high: None,
        })
    }

    pub fn lt(self, value: u64) -> Filter {
        Filter::Pred(Predicate::Int {
            column: self.0,
            op: CompareOp::Lt,
            value,
            high: None,
        })
    }

    pub fn lte(self, value: u64) -> Filter {
        Filter::Pred(Predicate::Int {
            column: self.0,
            op: CompareOp::LtEq,
            value,
            high: None,
        })
    }

    pub fn gt(self, value: u64) -> Filter {
        Filter::Pred(Predicate::Int {
            column: self.0,
            op: CompareOp::Gt,
            value,
            high: None,
        })
    }

    pub fn gte(self, value: u64) -> Filter {
        Filter::Pred(Predicate::Int {
            column: self.0,
            op: CompareOp::GtEq,
            value,
            high: None,
        })
    }

    pub fn between(self, low: u64, high: u64) -> Filter {
        Filter::Pred(Predicate::Int {
            column: self.0,
            op: CompareOp::Between,
            value: low,
            high: Some(high),
        })
    }

    pub fn eq_i64(self, value: i64) -> Filter {
        Filter::Pred(Predicate::SignedInt {
            column: self.0,
            op: CompareOp::Eq,
            value,
            high: None,
        })
    }

    pub fn ne_i64(self, value: i64) -> Filter {
        Filter::Pred(Predicate::SignedInt {
            column: self.0,
            op: CompareOp::Ne,
            value,
            high: None,
        })
    }

    pub fn lt_i64(self, value: i64) -> Filter {
        Filter::Pred(Predicate::SignedInt {
            column: self.0,
            op: CompareOp::Lt,
            value,
            high: None,
        })
    }

    pub fn lte_i64(self, value: i64) -> Filter {
        Filter::Pred(Predicate::SignedInt {
            column: self.0,
            op: CompareOp::LtEq,
            value,
            high: None,
        })
    }

    pub fn gt_i64(self, value: i64) -> Filter {
        Filter::Pred(Predicate::SignedInt {
            column: self.0,
            op: CompareOp::Gt,
            value,
            high: None,
        })
    }

    pub fn gte_i64(self, value: i64) -> Filter {
        Filter::Pred(Predicate::SignedInt {
            column: self.0,
            op: CompareOp::GtEq,
            value,
            high: None,
        })
    }

    pub fn between_i64(self, low: i64, high: i64) -> Filter {
        Filter::Pred(Predicate::SignedInt {
            column: self.0,
            op: CompareOp::Between,
            value: low,
            high: Some(high),
        })
    }
}
