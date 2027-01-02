# The new songs and how they count (written before any of them is scored)
- **Songs:** star.json. 14 whole songs of STAR Drums' own test set and 100 of its 6035 other pieces, drawn by lot (seed 2027). 12 test songs are left out: the same music as MDB Drums, which our rules were learnt on.
- **Known beforehand:** the 14 whole songs come from MUSDB18. The splitter has probably learnt from it, and dettato's drum network has heard its music without drums. So they count as a group of their own. Nobody of ours has learnt from the 100 pieces.
- **Beats:** 241 to 280, never used.
- **Drums:** BD kick; SD, SS, CLP snare; CHH, PHH closed hat; OHH open hat; CRC, CHC, SPC, RD, RB crash; all others percussion. Within 50 ms, every answer counts.
- **Decision:** a part gets its new rule when the mean of the three groups is better than what is installed. Both numbers are reported either way. Every candidate is frozen here before the score.
