# The new songs and how they count (written before any of them is scored)
- **Songs:** star.json. 14 whole songs of STAR Drums' own test set and 100 of its 6035 other pieces, drawn by lot (seed 2027). 12 test songs are left out: the same music as MDB Drums, which our rules were learnt on.
- **Known beforehand:** the 14 whole songs come from MUSDB18. The splitter has probably learnt from it, and dettato's drum network has heard its music without drums. So they count as a group of their own. Nobody of ours has learnt from the 100 pieces.
- **Beats:** 241 to 280, never used.
- **Drums:** BD kick; SD, SS, CLP snare; CHH, PHH closed hat; OHH open hat; CRC, CHC, SPC, RD, RB crash; all others percussion. Within 50 ms, every answer counts.
- **Decision:** a part gets its new rule when the mean of the three groups is better than what is installed. Both numbers are reported either way. Every candidate is frozen here before the score.
- **Counting:** hits of the same drum closer than 30 ms are one hit (a snare and a clap together, say), in the answers as in what the ears write. `score_star.py` holds the whole count and was written before any song was scored.
- **Put off:** two more networks, ADTOF and DrumUNet, are not tried yet. If they are, they get other songs of the 5935 that were not drawn.
- **Heard twice:** the same song on a card and on a processor gives slightly different numbers. Counted is GitHub's copy (processor), for every song it has; only where it has none, the copy of Kaggle, Colab or the user's PC. Decided before any STAR song was scored.
- **GitHub stopped early (2 January 2027, 21:40, before any STAR song was scored):** it was far slower than Kaggle on the whole songs, which Kaggle had finished. Songs that GitHub had not finished count with the copy of Kaggle, Colab or the user's PC, in that order.
