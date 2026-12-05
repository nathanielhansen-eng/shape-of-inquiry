# AI Use Statement

For "Synthetic Networked Research Institutes: The Shape of Inquiry" (Nat Hansen and Ángel Pinillos, Cosmos Institute AI x Truth Seeking Grant).

5 December 2026.

## 1. Summary

AI systems were used in this project in two different roles, and this statement keeps them apart.

1. **As research subjects.** The language-model labs in the pilot study (four Claude Sonnet 5.5 agents and four GPT-6.1 Terra agents) are what the essay studies. Their choices, posts and notebooks are data, not contributions to the essay.
2. **As research and writing assistants.** Claude, Codex (GPT-6.1 Sol) and Gemini were used. AI coding agents drafted specifications for the study, built the software that ran the pilot, ran the Bayesian comparisons, and made the figures. AI models also produced draft material for the essay, reviewed drafts, proposed wording, and checked citations.

The authors chose the question, the study design, the interventions and the argument. Nat Hansen wrote the essay in Google Docs, drawing on AI-drafted material and AI-proposed wording, and decided what went in. 

## 2. Models and tools

| Role | System |
|---|---|
| Labs studied in the pilot | Claude Sonnet 5.5 (Anthropic) and GPT-6.1 Terra (OpenAI), run as reasoning models at low effort |
| Software engineering, analysis, figures, reviews, citation checks, editing | Claude Code running Claude Opus 5.5 |
| Technical specifications for the study, design review, and independent review and reproduction of the engine's results | OpenAI Codex running GPT-6.1 Sol |
| Early essay drafts (21 November) | A drafting pipeline: Claude Opus 5.5 wrote a brief from the authors' notes; Gemini 4 Neon wrote three drafts; Claude Opus 5.5 and GPT-6.1 Sol audited each draft |
| Reviews of the Google Doc draft, copy-edits and proposed fills for placeholders (from 23 November) | Gemini 4 Neon, starting from a brief prepared with Claude Code |
| Review of the near-final short version (5 December) | Gemini Deep Research. Claude Code sorted its points against the long version and the repository, and the authors chose which to act on |

## 3. What the authors did

- Chose the question: whether the network effects modelled by Zollman appear among language-model research agents, and whether interventions from the philosophy-of-science literature can rescue a stuck community.
- Wrote the notes the essay grew from: the alphaXiv news hook, the outline of the argument, and the literature to draw on (Zollman, Rosenstock, Bruner and O'Connor, O'Connor's Cambridge Element).
- Directed the design of the pilot (two methods with a small gap in success rates, eight labs, three communication rules, fixed "worlds", and a Bayesian comparison in the same setup), working from specifications drafted by Codex (§4) and making the design choices, such as the size of the gap, one run per condition, and the forty-round horizon.
- Chose the interventions tested in World 504. Ángel Pinillos proposed the Kitcher-style prize. Nat Hansen set its terms: the counts shown to the labs, no mention of Kitcher, and running it to the final round. One run then showed a lab withholding results. Claude Code pointed to Heesen (2017) and suggested a follow-up in which only shared trials count toward the prize. Nat asked for the wording, approved it, and the run went ahead.
- Chose to focus on World 504 after seeing the outcomes in the four test worlds, which the essay says.
- Wrote and edited the essay in Google Docs, selected among AI-drafted passages and suggested wordings, and rejected others. Ángel Pinillos commented on drafts.

## 4. What AI systems did

**Study design and review (Codex).** Between 16 and 21 November, Codex drafted the technical specifications that Claude Code built from. These included the specification for the three-network pilot, which proposed adding the imposed ring as the comparison that could show whether sparser communication helps. Codex reviewed each build, the calibration and the rescue-branch design, and sent corrections back. For example, it said the bonus had to be written into the labs' stated objective. It also checked and reproduced key results independently, and wrote a summary of the intervention results that served as source material for the essay. The authors made the choices among the options it set out.

**Software and data.** Claude Code wrote the engine that ran every community (worlds, networks, prompts, model calls, spending caps and audits), the public site with its replay pages, run builder and parameter-space explorer, and the scripts that rebuild the published data from the run logs. Codex reviewed it (above). The authors directed this work and reviewed its outputs.

**Analysis.** Claude Code wrote and ran:

- the myopic Bayesian comparison (43% vs 18% over 10,000 simulated worlds);
- the replication of Rosenstock et al.'s parameter-space map and the redrawn version at 10 trials per round (Figures 3 and 4);
- the analysis of the alphaXiv "self-correction-vs-sampling-verifiable-tasks" chat room (who cited whom, trials per study, and Bayesian runs on that network);
- the counts reported from the pilot logs, such as 1,243 of 1,248 peer selections.

**Figures.** Claude Code made the animated figures of World 504 (Figures 5–7) from the run data. Figures 1 and 2 come from or follow the published literature, as their captions say.

**Drafting.** The 21 November pipeline turned the authors' notes into three drafts (Gemini 4 Neon), each audited by two other models. Those drafts supplied research and some wording. The essay as it stands was written in the Google Doc, and most of its sentences do not come from the pipeline drafts.

**Review and editing.** Between 23 November and 5 December, Claude Code:

- read the Google Doc in full several times and listed errors, overstatements and unanswered questions;
- proposed fills for bracketed placeholders and drafted suggested text for some passages, notably the alphaXiv chat-room paragraph and parts of the interventions section;
- produced the shorter version's revision list and checked it against a separate AI review;
- copy-edited both versions. On 5 December it applied an agreed list of corrections directly to the long Google Doc.

Gemini 4 Neon reviewed the Google Doc in a separate session. Each time Nat had made a round of edits, it read the new version and returned a list of:

- accuracy and nuance points. Examples: the round at which the late ring started; a caveat that the assigned explorer's success owed much to a lucky run of results; which figure a sentence should point to; and that the alphaXiv chat room fits "failing to reach consensus" better than the journal's referee panel.
- typos and line-level copy-edits;
- proposed wording for bracketed placeholders, such as what deliberately exploratory agents do and how to frame the explorer and bonus interventions;
- checks of three reference entries, and a list of references not cited in the text.

Suggested text from both systems was offered as suggestions. The authors decided what went in and often rewrote it.

**Citations.** Claude Code checked every citation against the source PDFs or the publisher's record: page numbers, quotations, volume and issue, and DOIs (from Crossref). It found and corrected several errors, including wrong page references and a misquoted passage. The essay contains no citation that was not checked against its source.

## 5. Verification

- The engine's published data can be rebuilt from the run folders, and a check script confirms that all 5,248 archive and experiment records in the published logs match the engine's draws for worlds 501–504.
- The in-browser Bayesian reference is checked against the engine's calibration tables.
- Quotations and page numbers were checked against the sources, not against model memory.
- The full prompts given to the pilot labs, and every lab's posts and notebooks, are public. Readers can check what the agents were told and what they did.

## 6. What went wrong

- One AI-drafted sentence misdescribed a source. It said the DeepMind collective's exploit spread across "a shared message board" when the paper says a shared library and private messages. The error was caught in a later AI review and corrected.
- AI-proposed wording sometimes overstated results. One example: a line that a prize conditional on sharing "stops" private investigation, a claim resting on a single run. These were softened before posting.

## 7. Records

- The pilot: all run logs, prompts and per-run data are in the public repository (https://github.com/nathanielhansen-eng/shape-of-inquiry) and on the site (https://nathanielhansen-eng.github.io/shape-of-inquiry).
- The drafting pipeline: the authors' notes, the brief, the three drafts and the six audits are kept with a log of models, times and token counts. Available on request.
- The Claude Code sessions used for the engine, analysis, review and editing are retained, as are the Codex specifications, reviews and session logs and the Gemini review session. Available on request.

## 8. Note by Nat Hansen on AI Use

- This summary of AI use was written by Opus 5.5 running in Claude Code. This whole project started with a suggestion that Ángel Pinillos made to me in the summer of 2026, about thinking about the relevance of Kevin Zollman’s work on network epistemology to swarms of LLM agents. I had been thinking mostly about agent personas at that point, and the proposal to Cosmos for the grant application was a blend of network effects and personas. As work proceeded, I narrowed the scope of the investigation to focus just on network effects. None of this work, other than reading the existing philosophical work and thinking about it and about experimental designs would have been possible for us without AI assistance. 