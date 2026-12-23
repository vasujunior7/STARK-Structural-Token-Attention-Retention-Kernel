"""Narration, one entry per beat. Sources for every number are in SOURCES.md."""
N = {
# ---- intro
"i1": "This is your handover briefing on STARK. By the end, you should be able to explain what the team built, why they built it, what is solid, what is not, and what comes next.",
"i2": "The most important thing first. STARK is really two projects under one name. Version one is an idea for a new method, called SubKV. Version two is a measurement study, which asks why even the best methods still lose information. The trustworthy results are in version two.",
"i3": "We will go in order: the problem, the version one idea, a reality check, the competing methods, the measuring tool, the three findings, and finally what you inherit.",
# ---- problem
"p1": "A language model reads text as tokens. For every token, each layer stores a key and a value, so that later tokens can look back at it. That store is the KV cache.",
"p2": "Here is the look-back. A new token forms a query, and compares it with every stored key. Softmax turns the matches into weights that sum to one. The result is a weighted average of the values. Think of the key as the label on a drawer, and the value as what is inside.",
"p3": "The cost grows with every token. For Llama 3.1 8B, it is 32 layers, times 8 key-value heads, times 128 numbers, times two for key and value, times two bytes. That is 128 kilobytes per token. At four thousand tokens, half a gigabyte. At 128 thousand, sixteen gigabytes, about as much as the model itself.",
"p4": "Eviction is the simple response: throw entries away. The hard part is choosing which ones. We want a small set to keep, within a budget, that changes the model's answer as little as possible.",
"p5": "One detail drives this whole project. If you compress a document before anyone has asked a question, the method cannot know what will matter. This is called question hidden. In our own runs, SnapKV removes half the cache and scores 88.9 when it can see the question, but only 69.5 when it cannot.",
# ---- v1
"a1": "Version one starts from a criticism. Most methods score tokens one at a time, and keep the top scorers. But meaning lives in groups. If one passage says who a person is, and another says where they work, keeping only one of them may be useless.",
"a2": "So SubKV turns the text into a graph. Cut the tokens into chunks of 32. Each chunk is a node. Two chunks are joined when one pays strong attention to the other.",
"a3": "The edge weight is simply the average attention, from every token in one chunk to every token in the other. Edges weaker than 0.02 are dropped as noise.",
"a4": "Next, find the communities. The Louvain algorithm looks for the grouping with the highest modularity. Read the formula as actual minus expected. It takes the real connection between two chunks, and subtracts what you would expect by chance, given how connected each one is. A good group is tied together more than chance.",
"a5": "Each community is called an episode. Its score is the total attention its chunks receive. Then fill the budget from the best episode down, with one rule: an episode goes in whole, or not at all. If it does not fit, skip it. Any space left over goes to the best single tokens.",
# ---- reality check
"r1": "Now the part you must know before presenting this to anyone. The README says SubKV beats SnapKV, 51 percent to 47.5. The team's own audit, on the twentieth of November, found that this claim is not supported.",
"r2": "First, what was measured. The code never removes anything from a KV cache, and the model never writes an answer. It picks tokens, turns them back into text, and checks whether the answer string is still in there. So this accuracy is really a text survival rate.",
"r3": "Second, the size of the gap. In the most recent table, on HotpotQA, SubKV has 41.5 and SnapKV has 41. Out of two hundred questions, that is one question. The uncertainty on each number is about three and a half points.",
"r4": "Third, the baselines were simplified versions of the published methods. The raw logs are lost. The eight millisecond overhead claim has no timing code behind it. And the SubKV paper mixes numbers from two different runs.",
"r5": "So the fair summary is this. Version one is an interesting idea with a working prototype, and no valid evidence yet. It has not been disproved. It has not been properly tested. That is why version two exists.",
# ---- field
"f1": "Version two began with a hard look at the competition. Every method answers one question: how do I decide which entries matter?",
"f2": "H2O keeps tokens that have already received a lot of attention. SnapKV keeps what the last tokens of the prompt are looking at. Expected Attention models future queries as a bell curve, and works out the attention each entry should expect. LU-KV gives every attention head its own budget. And KVzip checks which entries the model needs in order to repeat the context back.",
"f3": "Here they are with 87.5 percent of the cache removed and the question hidden, measured on the team's own hardware. The full cache scores 95.8. Expected Attention alone collapses to 45.3. With per-head budgets from LU-KV, it reaches 91.8. KVzip plus gets 93.3. SubKV is not on this chart, because it has never been run in this test.",
"f4": "Look at what that means. Other people have already fixed most of the failure. One more scoring rule would be chasing the last few points. So the team changed the question.",
"f5": "What do the best methods still lose? That leftover damage is called the residual. Where does it live? How does it travel? And what part of the network carries it?",
# ---- instrument
"m1": "To answer that, you need to measure damage precisely. Take the correct answer, and ask how surprised the model is by it. Surprise is the negative log of the probability. Damage is how much the surprise goes up after eviction. This is called delta N L L.",
"m2": "For a feel of the scale: damage of 0.16 means the model gives the right token roughly 15 percent less probability than before.",
"m3": "Next, a replay tool, called the oracle. It imitates eviction by adding minus infinity to an attention score. After softmax, that weight is exactly zero, so the entry cannot be read. On a small high-precision model, this matches real deletion to better than one part in a trillion. On the full 8B model, it stays inside the allowed noise.",
"m4": "Now the central idea: repair one part, and see if the patient recovers. Run the damaged model, but set one component back to the values it had with the full cache. Recovery is the share of the damage that disappears. Zero means no help. One means fully healed.",
"m5": "There are two suspects. Attention heads read the cache directly, and move information between tokens. M L P neurons work inside each token, processing what has arrived.",
"m6": "How do we know the tool is not fooling us? The team hand-built six tiny models where the true answer is known. The tool got all six right, on five random seeds, and a deliberately broken version failed every time. The decision rules were also written down before the held-out data was opened.",
"m7": "Not every check passed, and that is recorded too. A fast gradient shortcut failed its test, so the team uses exact replays instead. And a published set of neuron groups, found on the base model, did not carry over to the instruct model, so it was dropped.",
# ---- where
"w1": "Finding one. Where does the residual live? Not in finding a needle in a haystack. The best methods already solve that, down to the noise floor. The damage that remains is mostly in aggregation, like finding the most common words, and in question answering.",
"w2": "The intuition: a needle sits in a few entries, so a good method can save them. Finding the most common words needs a little evidence from everywhere, and that is exactly what heavy eviction removes. That reading is mine. The numbers are the team's.",
# ---- how
"h1": "Finding two. How does the damage travel? There are two roads. On the direct road, the answer looks for an entry, and it is gone. On the relayed road, the question reads the damaged context first, and the answer then reads the question.",
"h2": "To split the blame, break only the first road, then only the second, then both. The parts do not add up neatly, because the roads interact. The Shapley value is the fair split: average what a road costs when it breaks first, and when it breaks second.",
"h3": "For question answering, 62 to 70 percent of the damage is relayed through the question. For word counting, it is only 9 to 14 percent. And if the method sees the question before compressing, the relayed share for question answering drops to between 6 and 12 percent.",
# ---- rank
"k1": "Finding three. What carries the damage: heads or neurons? The planned test on Llama restored a matched size of 32 from each family. The result was inconclusive. Neither side clearly passed the bar of 0.1, and the team reported it that way.",
"k2": "But as more is restored, heads flatten out, while neurons keep climbing. That pattern was spotted after the fact. So the team wrote it down as a prediction, and tested it on 40 fresh examples. It was confirmed. At size 128, neurons lead by about 0.1.",
"k3": "The picture for Llama is that damage is spread thinly over many neurons, so a small patch cannot fix it. The fair comparison is to restore everything in each family. That maximum is called the ceiling.",
# ---- what
"c1": "This is the main result. In Llama, restoring all the neurons in a four-layer band recovers 39 percent of the damage. Restoring all the heads recovers only 10.",
"c2": "Yi shows the same pattern: 57 percent for neurons, 33 for heads. But Mistral flips it. Heads recover 65 percent, and neurons only 22.",
"c3": "In all three, the error bars do not overlap, which was the team's rule for naming a winner. So there is no universal answer. What carries the damage depends on the model.",
"c4": "A fourth model, Qwen, is ambiguous: 71 against 77, with overlapping error bars. It ran under different settings, so do not compare its heights with the others. When Llama was run under Qwen's settings, it was still carried by neurons.",
"c5": "Why does this matter? The methods the team examined choose entries using signals from attention heads. If a model's damage runs through neurons, those signals could be missing part of it. That is a promising hypothesis for the next paper. It is not yet a result.",
# ---- handover
"z1": "Know the limits. Yi has only 11 examples, and it replaced the model that was originally planned. Llama and Yi share an architecture. The tasks are synthetic, with one main setting. Some rules were changed along the way, and each change is logged. We know that the carrier differs, but not why. And version two claims no new method, and no memory savings.",
"z2": "The plan is two papers. Paper one is this audit, aimed at a workshop, and a full draft exists. Paper two would use the finding: an eviction method that adapts to what carries the damage in each model, and beats the best rival. That needs new experiments.",
"z3": "Three things to fix early. The README still advertises the unsupported SubKV result. The draft of paper one says eviction keeps a budget of 0.875, when 87.5 percent is what gets removed. And the status section of the team handbook is out of date.",
"z4": "To take over, read in this order. The findings report. The paper one draft. The gates file, which holds every decision rule. Then two pieces of code: the replay oracle, and the mediation instrument.",
"z5": "If you remember one thing, make it this. STARK began by asking which tokens to keep. Its real contribution, so far, is a trustworthy way to ask what breaks when you throw them away. And the answer depends on the model.",
}
