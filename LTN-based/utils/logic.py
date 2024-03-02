import ltn

import numpy as np

Not = ltn.Wrapper_Connective(ltn.fuzzy_ops.Not_Std())
Forall = ltn.Wrapper_Quantifier(ltn.fuzzy_ops.Aggreg_pMeanError(p=2), semantics="forall")
And = ltn.Wrapper_Connective(ltn.fuzzy_ops.And_Prod())

formula_aggregator = ltn.Wrapper_Formula_Aggregator(ltn.fuzzy_ops.Aggreg_pMeanError(p=2))
def get_A(LTN_Model):
    A = ltn.Predicate.FromLogits(LTN_Model, activation_function="softmax", with_class_indexing=True)
    return A

def axioms(A, data, labels, num_class, training=True):
    l = dict()
    for d in range(num_class):
        l[d] = (ltn.Constant(d, trainable=False))
    labels = np.reshape(labels, (len(labels),))
    x_t = data[labels == 0]
    x_f = data[labels != 0]
    var_t = ltn.Variable("x_t", x_t)
    var_f = ltn.Variable("x_f", x_f)
    axiom = Forall((var_t, var_f),
               And(
                   A([var_t, l[0]], training=training),
                   Not(A([var_f, l[0]], training=training))
               )
    ).tensor
    return axiom

def axioms_binary(A, data, labels, num_class, training=True):
    l = dict()
    for d in range(num_class):
        l[d] = (ltn.Constant(d, trainable=False))
    labels = np.reshape(labels, (len(labels),))
    axioms = []
    payload = dict()
    for i in range(num_class):
        tmp = data[labels == i]
        if (tmp.shape[0] > 0):
            payload[i] = ltn.Variable("x" + str(i), tmp)
            curr = Forall(payload[i], A([payload[i], l[i]], training=training), p=p)
            axioms.append(curr)
    return formula_aggregator(axioms).tensor




