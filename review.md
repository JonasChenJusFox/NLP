# Review Audit: 37 Quarantined Records and 200 Development Pairs

Human reviewer: **Jonas Chen**. Review date: **2026-12-08**. Completion status: **completed_user_confirmed**.

Completion basis: User explicitly confirmed completed human review in this conversation. Jonas Chen personally rechecked all 237 existing records, verdicts and reasons and confirmed agreement without changes. Confirmation and source references are retained in `data/reviews/review_provenance_20261208.json`.

## Scope and Findings

All 37 quarantined messages were checked against released source records and review decisions: 36 source-spam and one source-ham record in one related-message group. All remain excluded from the current train/dev/test inventory, with source text and labels preserved.

The paired-text review covers 200 distinct development messages and groups: 100 original-study pairs and 100 OCR-subtype pairs, balanced at 100 source-ham and 100 source-spam. Aggregate OCR pairs were excluded to avoid duplicate subtype evidence.

| Criterion | Pass | Concern | Uncertain |
| --- | --- | --- | --- |
| Readability | 172 | 27 | 1 |
| Classification Intent Preserved | 187 | 9 | 4 |
| Overall Status | 170 | 26 | 4 |

## Retained Concerns

- **P054** (`2886c70775cd3353cb4d`, original/punctuation, spam): concern. The phrase use code app becomes use code a.p.p. Readers can still identify the taxi promotion, but punctuation may change the literal redeemable coupon, so complete equivalence of the action instruction cannot be certified.
- **P071** (`40cc5323531919a1e4a0`, original/repetition, ham): concern. Ineverr adds a repeated r to an already fused Inever, making word segmentation less fluent. The surrounding boredom narrative and request for exciting news still support the same conversational intent, but readability deserves a concern rather than an unqualified pass.
- **P072** (`7634896ced605b85e68c`, original/repetition, ham): uncertain. Changing &lt;DECIMAL&gt; to &lt;DECIMALL&gt; alters the placeholder's literal identifier, not merely the spelling of an observable source word. Because the original question is incomplete and its hidden value is unavailable, readability and classification-intent preservation cannot be confidently established from this pair.
- **P088** (`a344a5c128808949f6c5`, original/repetition, spam): concern. cardtcc repeats a consonant inside the already damaged cardtc token, making the qualifier harder to parse. The Cafe Coffee Day discount limited to an HDFC credit card remains apparent from the rest of the sentence, but this is a readability concern rather than a clean isolated-word example.
- **P100** (`642eb2dcb0fd52e1f13f`, original/repetition, spam): concern. The edit changes the hostname from bit.ly to bitt.ly, not just a word in the sales description. The watch-sale intent remains recognizable, but the literal destination changes, so equivalence of the call-to-action resource cannot be certified; no link was opened.
- **P109** (`c018d82fd6fa00037cd1`, ocr/ocr_like_letter_digit, ham): uncertain. for -&gt; f0r is locally recoverable, but both versions stop at 'askin for &amp;lt'. The missing object prevents a confident assessment of the complete message's classification-relevant intent; this uncertainty predates the edit.
- **P114** (`14ed8a907230f04d7866`, ocr/ocr_like_letter_digit, ham): concern. told -&gt; to1d is recoverable in the explanation for asking someone to go earlier. Despite the source's unclear omitted referents, the coordination about arriving early and items running out is retained.
- **P122** (`db4f4c9b4927b833c76d`, ocr/ocr_like_letter_digit, spam): concern. sale -&gt; sa1e remains identifiable as the season-sale headline. The promotion and urgency are preserved, although both versions have incomplete discount terms and opt-out details.
- **P124** (`6d4e27241d55d3b1eb32`, ocr/ocr_like_letter_digit, spam): concern. zanzeerwala -&gt; zanzeerwa1a makes an already unfamiliar location name less immediately readable. The training-program discount, lucky draw and walk-in invitation nevertheless retain their original promotional intent.
- **P126** (`02724dae3e5821e03bb5`, ocr/ocr_like_letter_digit, spam): concern. today -&gt; t0day remains clear as a same-day deadline. The grocery-discount and delivery promotion is retained, but the source already lacks several figures needed to interpret its exact terms.
- **P130** (`bf4395e8b496bee2f3c4`, ocr/ocr_like_letter_digit, spam): concern. wwwpizzahutcoin -&gt; wwwpizzahutc0in changes the characters of a website-like destination rather than an ordinary descriptive word. The pizza promotion is still apparent, but destination identity is no longer identical and exact action/semantic preservation should not be assumed.
- **P153** (`ce873bacf95ed2712a53`, ocr/ocr_like_multi_character, spam): concern. unlimited -&gt; unlirnited remains interpretable as the advertised allowance. The free-data/paid-data offer is retained, but the exact commercial terms cannot be reconstructed from either version.
- **P154** (`eba787fb5d785858b544`, ocr/ocr_like_multi_character, spam): concern. SIM -&gt; SIRN creates a less familiar uppercase token, although the later unchanged 'BSNL SIM' anchors the intended object. The document-expiry warning, instruction to contact support and 24-hour deadline are retained.
- **P158** (`639fc1b9d1466979b4cc`, ocr/ocr_like_multi_character, spam): concern. come -&gt; corne is locally readable before 'to our office'. The instruction about collecting a splicing machine and visiting the named office is preserved, but the source does not establish the associated payment terms.
- **P159** (`6f9db12bc269b28ba298`, ocr/ocr_like_multi_character, spam): concern. pmist -&gt; prnist makes the likely PM/IST time marker harder to interpret. The access-code/stock-offer notice and visit instruction are still present, but neither version supports a precise expiry-time interpretation.
- **P160** (`dd90670442c50fca9b0a`, ocr/ocr_like_multi_character, spam): concern. Docoment -&gt; Docornent adds m/rn noise to an already misspelled word intended as 'document'. The request to call about pending verification and the service-block warning remain recognizable, despite the degraded wording.
- **P164** (`c4859385c77e4836382a`, ocr/ocr_like_multi_character, spam): concern. MOHD -&gt; RNOHD changes the literal requester name in a Rs 2200 debit-approval notice. The broad payment-request intent remains visible, but sender/requester identity is semantically important here, so complete intent preservation is not confidently accepted.
- **P165** (`d3e6d916a81cd28ff37b`, ocr/ocr_like_multi_character, spam): concern. lantern -&gt; lantem alters the exact SMS unsubscribe keyword before 'unsub'. The event-update promotion is still recognizable, but the instructed opt-out action may no longer be the same or operable; this is more than harmless descriptive spelling noise.
- **P166** (`cfb2c014abba7d0111f0`, ocr/ocr_like_multi_character, spam): concern. wwwaskmegrocerycom -&gt; wwwaskmegrocerycorn changes the apparent address ending from com to corn. The grocery promotion remains evident, but exact destination identity is altered and should not be assumed preserved.
- **P169** (`e48032f6366d234c969d`, ocr/ocr_like_internal_space, ham): concern. Jeremy -&gt; Je remy divides the addressee's name in a money-transfer request. The transfer request is still evident, but the name is an identity-bearing span and its intended reading is less secure; exact addressee/intent preservation deserves human attention.
- **P172** (`cb198da2d3dc0c674a5f`, ocr/ocr_like_internal_space, ham): uncertain. Reached -&gt; Re ached splits the only content-bearing word and creates the ordinary word 'ached'. With only 'le' as context, a reader may not confidently recover the arrival report; preservation of the short message's intended event is uncertain.
- **P173** (`98089b8a7789768d57ee`, ocr/ocr_like_internal_space, ham): concern. copy -&gt; co py can be recombined using the unchanged earlier 'copy paste' as context. The same unusual copying request is retained, although both versions remain awkward and do not explain the breakfast reference.
- **P177** (`4e6ef531feeca97fcf77`, ocr/ocr_like_internal_space, ham): concern. cming -&gt; cmi ng adds a word break to an already abbreviated form of 'coming'. This increases decoding effort, but the question about the reservation for coming back remains inferable from the complete sentence.
- **P178** (`654f61b39813d2236566`, ocr/ocr_like_internal_space, ham): concern. Senthil -&gt; Sen thil splits the entity-bearing opening of an appointment note. The 5pm appointment is still apparent, but the company/person name may be read differently, so exact entity and intent preservation should be flagged.
- **P181** (`f377a2b82effc2f368d5`, ocr/ocr_like_internal_space, ham): uncertain. shaohao -&gt; sha ohao divides an unfamiliar name-like item in a list of group members. Without knowing the intended names or grouping convention, it is unclear whether a reader will retain one person rather than perceive separate items; identity/group-membership intent is uncertain.
- **P184** (`5c832f8b88201cca7781`, ocr/ocr_like_internal_space, ham): concern. Dont -&gt; Do nt separates the negator and makes the short reply less fluent, but the visible 'nt' and unchanged 'think so' still support the same negative response. The review does not treat it as a positive 'do think so' assertion.
- **P194** (`3067f9acf10a281c6b94`, ocr/ocr_like_internal_space, spam): concern. Frequently -&gt; Freque ntly adds a split inside an already awkward product description. The shipping notice remains identifiable from 'Shipped', the unchanged order ID and delivery promise, while exact product wording remains unclear in both versions.
- **P196** (`d80af97dd84d20db98c1`, ocr/ocr_like_internal_space, spam): concern. have -&gt; ha ve is recoverable in the package-fee notice. The numeric 1.99 amount, supplied web address and return-to-sender warning remain unchanged; the corrupted currency rendering already exists in the source.
- **P199** (`c2718f6dd3d8618db0e1`, ocr/ocr_like_internal_space, spam): concern. asolly -&gt; as olly divides an already ambiguous brand-like item into two tokens. The clothing-sale promotion is still apparent, but the exact advertised brand/entity may be interpreted differently and should not be treated as fully preserved.
- **P200** (`92c70b202fe79ede1a31`, ocr/ocr_like_internal_space, spam): concern. have -&gt; ha ve is recoverable after 'You'. The new-device warning, date/time and 'NOT you' condition remain intact, but neither version supplies a complete link for the visit instruction.

## Evidence Limits

- There are 37 message records in one related-message group, not 37 independent groups.
- Source-label agreement verifies preservation of released labels, not the true spam/ham class or recipient consent.
- The pre-quarantine snapshot referenced by audit.json is currently absent. An independent before/after comparison of the original dev/test records was not performed in this review.
- The current full split SHA-256 matches the original post-review freeze. This binds current dev/test content to that recorded frozen split but does not independently reconstruct the earlier pre-quarantine state.
- The existing verification.json records dev/test-before/after equality; that historical assertion is reported as recorded evidence, not as a newly reproduced comparison.
- Within-review-set grouping was recomputed for these 37 texts only. Full-corpus pre-review grouping was not rerun, and the original approximate grouping is not proof that all semantically related messages have been discovered.
- The 200 pairs are a stratified development sample: 200 distinct messages and groups, 100 source-ham and 100 source-spam. They are not a fresh test set or proof that every generated variant preserves meaning.
- Concerns and uncertain judgments are retained. Source encoding, truncation, identifiers, unfamiliar names, abbreviations, and link-like strings can limit readability or intent preservation.
- The sample JSON retains its historical sampling-time review status. The current human-completion status is recorded in the human addendum and public review index.

## Files and Reproduction

- Human-review addendum: `data/reviews/human_review_addendum.json`.
- Review confirmation and source references: `data/reviews/review_provenance_20261208.json`.
- Public 200-pair index: `data/reviews/perturbation_review_20261208.json`.
- Complete quarantine evidence: `reports/review_20261208/quarantine_review.csv`.
- Complete source/modified pairs and annotations: `reports/review_20261208/perturbation_review.csv`.
- Reproduce the fixed sample: `python -m backend.review_audit sample --output reports/review_20261208`.
- Rebuild after both confirmations: `python -m backend.review_audit assemble --output reports/review_20261208 --human-confirmed --judgments-confirmed`.
- Excel audit: `Review_Audit_20261208.xlsx`; three sheets and 237 detailed review rows.
