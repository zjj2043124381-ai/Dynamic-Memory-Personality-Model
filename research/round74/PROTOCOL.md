# R74 | Buy up to six checks, and choose whether to use them

**PARTIAL / BLOCKED**. Prospective synthetic check, same generator as
[R72](../round72/PROTOCOL.md), different seeds and purchase rule. Mixed
development results known. Never pool as four independent populations.
Python 3.12.15. Fit on uniform logged orders from 74001 and 74002.
Calibrate separately on 74003. Development 74004–06. Formal 74071–74100
inclusive with 96 profiles each, all four locked [scenarios](../round72/timing.py).

Use the [finite-horizon reservation rule](option.py). One buyer may
decline orders, buy at most six for 10 micro-Brier each and change at most
two predictions. Reserve 625 micro per change without refunds. The
fee-inclusive bound is 1,310 micro per trajectory against unverified
predictions. Calibration uses a Beta(3,3) prior and posterior mean at least
.60 conditional on an actual flip. Only one history cell was supported by
two observed fixes and no damage in calibration. No increase of support,
threshold tuning or alternate cell choice on new seeds. Disclose when the
limited policy is identical to greedy, performs no actions or has fewer
eligible users. No causal attribution to opportunity pricing in such cases.

Compare the primary with every other online control and report losses
against free inaction including the number of profiles served and harmed.
Predefine favorable performance against an online control as strictly
lower mean cost-inclusive loss, no greater harm count and no higher
marginal 5% excess tail versus no check, across every scenario. Also require
positive gross value after actual charges versus no check, nonzero moves
and no violation of the bound. Separately report four policies sharing
one order list (adoption veto × limit), oracle ceilings, same-purchase
count uniform expectation, a free price and charging the entire allowance.
Offline upper bounds and retrospective matching are diagnostic only.
The unit is micro-Brier per query except where totals are explicitly
declared. Actual processor-cost superiority remains blocked.

[Bandits with Knapsacks](https://arxiv.org/abs/1305.2545) motivates
separating budget ceilings from compulsory spending.
[Source verification](https://arxiv.org/abs/2611.36401) motivates
including unsuccessful checks in the bill.
