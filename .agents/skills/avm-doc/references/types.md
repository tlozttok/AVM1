# Record types

Every record declares exactly one `type` in frontmatter. The type selects the skeleton in
[templates/](../templates/) and the filename prefix, and the documentation check rejects a value
outside the declared list.

## The shared header block

Every record opens with a title and a header block. `AGENTS.md` requires a record to state time,
background, cause, action, and effect; that is this block.

```markdown
# <title>

**时间**: <YYYY-MM-DD>
**背景**: <the situation that made this activity necessary>
**起因**: <the specific trigger>
**行动**: <proposed action or actual work, according to record type>
**影响**: <anticipated consequences or observed effects>
```

`**状态**` is retired. Lifecycle state is the directory the record lives in
([lifecycle.md](lifecycle.md)); a free-text status line cannot be read by a machine and drifts from
the location.

An optional byline may include a name and relevant, verified, disclosable context such as model
identifier, host environment, revision or reported usage metrics. Omit unavailable details.
Write for a reader without chat history. A reference helps verification, but the reader must be
able to understand the problem and the reasons for the decision from the document itself.

## `question` — question sheet

Job: put a bounded set of questions to the developer and record the answers.

Owes: the questions as separate items, each with its own answer area; the developer's answers
recorded verbatim as author statements with the date; and no conclusion the developer did not
state. A question sheet that argues a position is a `discussion`.

The exploration that produced the questions is written as continuous prose without Markdown. Only
the questions use Markdown, each followed by an answer area.

Never fabricate an answer, and never paraphrase the developer's answer into a stronger claim than
they made.

## `discussion` — proposal

Job: argue a feature, requirement, philosophy, architecture, or vision question to a position.

Owes: the situation that exposed the problem, who depends on it, the constraints, and what
is observed versus inferred. Explain the alternatives against the same criteria, why each is
attractive, the trade under consideration and what would reverse the recommendation. A proposal is never archived while it is live.

## `design` — code design draft

Job: specify the code design before implementation.

Owes: the module boundaries, what each side owns, the data that crosses the boundary, the failure
behavior, and what the design deliberately does not do. A design that only enumerates the current
code is a `report`.

## `plan` — analysis and change plan

Job: analyse the codebase and state the exact change, its evidence, and its acceptance.

Owes: a self-contained account of what went wrong, how it arose, what happens if we leave it
alone, and why this change is preferable to plausible alternatives. Tie each proposed step to a
cause and a verifiable outcome. Include scope, compatibility costs and unresolved decisions. A plan states a modification to the existing system that reaches a
goal — no more and no less.

A plan never implements a design that conflicts with the existing architecture. A conflicting change
waits until the developer authorises the removal of the old architecture.

## `feedback` — review findings

Use [the feedback template](../templates/feedback.md) to evaluate an existing design, implementation
or observed behavior. Identify the reviewed version and scope. Distinguish a reproduction from a
source inspection or an inferred risk. Give each finding an expectation and its basis, evidence,
impact, a recommendation and a concrete check that would resolve it. State what was not verified.

Link the reviewed work and preserve its original claims. Keep proposed implementation steps in a
`plan` and evidence of actual fixes in a `report`. An open finding authorizes no code changes.

## `report` — change and test result report

Job: report what changed and what the tests showed.

Owes: the change as implemented, differences from the proposal and their reasons, the exact commands run, the observed result including failures, and
what remains open. A claim about an operation is admissible only if the operation was run; if it
could not be run, name who can verify it instead of asserting the behavior.

## Adding a type

A new type requires all three, together:

1. a distinct skeleton in `templates/`;
2. an unambiguous position in the records tree or a declared owner;
3. a focused check that maps records to it.

Two of the three is not enough. A new value in frontmatter with no skeleton is not a type.
