"""Single bAbI tasks for the screening run. The upstream `babi` task mixes all 20; its `task` column is filtered here.
lm_eval applies process_docs to the few-shot (train) split too, so the shots come from the same task."""


def qa1(docs):
    return docs.filter(lambda d: d["task"] == 1)


def qa2(docs):
    return docs.filter(lambda d: d["task"] == 2)


def qa3(docs):
    return docs.filter(lambda d: d["task"] == 3)
