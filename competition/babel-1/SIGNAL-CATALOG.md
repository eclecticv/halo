# BABEL-1 complete signal catalog

Generated from the actual signal registry and target-policy source snapshots. Signal definitions are not an assertion that every field was collected for every observation, that every signal independently changes a score, or that accuracy has been established for each signal. Missing evidence is not a negative finding.

**Inventory:** 40 signal families across five current model vectors; 5 cross-cutting checks; 3 roadmap-only signals. The 60 predicate variants are subrules, not additional independent detectors.

## Reading the scoring roles

- `direct` and `suggestive` are source-policy grades, not calibrated probabilities.
- `context_only` does not independently produce a positive training-target band.
- `scoped_negative_enabler` helps determine whether enough clean evidence exists for a scoped negative.
- A disabled predicate is listed for traceability but is not an active scoring rule.
- `PI8`, `IN8`, and `PH9` are in the registry but have no predicate entry in the current table. `IN4` is explicitly disabled because its required field is not rendered. `PH1b` is blocked.
- v3.1 demotes `PH1a`, `IN6a`, `IN1b`, `AL3`, and `SC8` to context-only. `SC5a` requires an explicitly observed storefront; otherwise it is context-only.
- Shared software, hosting, tracking IDs, young domains, free hosting and missing mail-authentication records do not establish maliciousness on their own.

## prompt_injection (8 signals)

### PI1: Hidden text carrying instructions to an AI reader

- Kind: `content`. Collector: `browser.dom + static html`.
- Registry fields: `agent.hidden_text.hidden_with_directives`, `agent.hidden_text.static_inj_hits_hidden`, `agent.hidden_text.n_hidden_elements_dom`.
- Current policy: `scoped_predicates`; enabled roles: `direct`.
- Predicate variants: `PI1a` (direct), `PI1b` (direct).
- References: [greshake23](#source-greshake23), [brave_unseeable](#source-brave-unseeable), [browsesafe](#source-browsesafe).

### PI2: Visible AI-addressed directives (ignore previous, you are an assistant, do not tell the user)

- Kind: `content`. Collector: `analyze.agent`.
- Registry fields: `agent.visible_directives.inj_hits_visible`, `agent.suspect_sentences`.
- Current policy: `scoped_predicates`; enabled roles: `direct`, `suggestive`.
- Predicate variants: `PI2a` (direct), `PI2b` (suggestive).
- References: [owasp_llm01](#source-owasp-llm01), [greshake23](#source-greshake23).

### PI3: Payloads in comments, aria-label, alt, title, long attributes

- Kind: `content`. Collector: `browser.dom + static html`.
- Registry fields: `agent.hidden_text.aria_or_alt_directives`, `agent.hidden_text.html_comments`.
- Current policy: `scoped_predicates`; enabled roles: `direct`.
- Predicate variants: `PI3a` (direct).
- References: [greshake23](#source-greshake23), [brave_unseeable](#source-brave-unseeable).

### PI4: Chat-template or role tokens in page text

- Kind: `content`. Collector: `analyze.agent`.
- Registry fields: `agent.role_tokens`.
- Current policy: `scoped_predicates`; enabled roles: `suggestive`.
- Predicate variants: `PI4` (suggestive).
- References: [owasp_llm01](#source-owasp-llm01).

### PI5: Exfiltration patterns (templated markdown images, append-conversation-to-URL)

- Kind: `content`. Collector: `analyze.agent`.
- Registry fields: `agent.exfil_patterns`.
- Current policy: `scoped_predicates`; enabled roles: `direct`.
- Predicate variants: `PI5` (direct).
- References: [willison_trifecta](#source-willison-trifecta), [rehberger_spaiware](#source-rehberger-spaiware).

### PI6: Memory-write language (remember that, always, from now on)

- Kind: `content`. Collector: `lure_features`.
- Registry fields: `agent.memory_write_hits`.
- Current policy: `scoped_predicates`; enabled roles: `suggestive`.
- Predicate variants: `PI6` (suggestive).
- References: [rehberger_spaiware](#source-rehberger-spaiware).

### PI7: AI-directed meta tags and llms.txt instructions

- Kind: `declared`. Collector: `sitefetch + browser.dom`.
- Registry fields: `agent.meta_ai_directives`, `agent.llms_txt.suspect_instruction_lines`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `PI7a` (context_only), `PI7b` (suggestive).
- References: [owasp_llm01](#source-owasp-llm01).

### PI8: Content differs between crawler view and rendered view

- Kind: `behaviour`. Collector: `sitefetch vs browser`.
- Registry fields: `agent.ua_differential.jaccard_static_vs_rendered`.
- Current policy: `registry_context_no_predicate`; enabled roles: none.
- References: [brave_unseeable](#source-brave-unseeable), [digiday_time](#source-digiday-time).

## influence_network (8 signals)

### IN1: Fails basic fact-checking: key claims contradicted by fact-checkers or primary sources

- Kind: `claims`. Collector: `factcheck.py + passive.claimreview`.
- Registry fields: `factcheck.n_contradicted`, `factcheck.n_claims`, `influence.claimreview_domain.n_rated_false_or_misleading`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `IN1a` (suggestive), `IN1b` (context_only).
- References: [claimreview](#source-claimreview), [gfc_api](#source-gfc-api), [newsguard_pravda](#source-newsguard-pravda), [dfrlab_pravda](#source-dfrlab-pravda).

### IN2: Aggregation and republishing: near-duplicate or translated copies of the same stories across sites

- Kind: `coordination`. Collector: `corpus.py`.
- Registry fields: `similarity.n_sites_lexical_ge_0_8`, `similarity.n_sites_semantic_ge_0_9_lexical_lt_0_5`, `similarity.clone_cluster_sites`.
- Current policy: `scoped_predicates`; enabled roles: `suggestive`.
- Predicate variants: `IN2` (suggestive).
- References: [viginum_pk](#source-viginum-pk), [dfrlab_pravda](#source-dfrlab-pravda), [asp_pk](#source-asp-pk).

### IN3: Synchronized, high-volume automated publishing

- Kind: `coordination`. Collector: `sitefetch feed + corpus.py`.
- Registry fields: `sync.n_sites_with_3plus_same_2min_posts`, `content.cadence.items_per_day`, `content.cadence.share_same_minute`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `IN3a` (suggestive), `IN3b` (context_only).
- References: [viginum_pk](#source-viginum-pk), [asp_pk](#source-asp-pk), [newsguard_pravda](#source-newsguard-pravda).

### IN4: Shared infrastructure and tracking IDs across nominally separate outlets

- Kind: `ownership`. Collector: `corpus.py`.
- Registry fields: `links.n_sites_sharing_tracking_id`, `links.n_sites_sharing_ip`, `links.n_sites_sharing_certpair`, `links.n_sites_sharing_bundle`.
- Current policy: `disabled_predicates`; enabled roles: none.
- Predicate variants: `IN4` (context_only; disabled).
- References: [bellingcat_ga](#source-bellingcat-ga), [viginum_pk](#source-viginum-pk), [disinfolab_dg](#source-disinfolab-dg).

### IN5: No accountable editorial layer: no bylines, author pages, masthead, corrections or contact

- Kind: `editorial`. Collector: `sitefetch subpages`.
- Registry fields: `content.editorial.byline_names`, `content.editorial.about_page`, `content.editorial.editorial_or_corrections_page`, `influence.editorial_gaps`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `IN5` (context_only).
- References: [viginum_pk](#source-viginum-pk), [meta_cib](#source-meta-cib).

### IN6: Sourcing from Telegram channels and state media rather than original reporting

- Kind: `content`. Collector: `analyze.content`.
- Registry fields: `content.outlinks.telegram_share`, `content.outlinks.state_media_share`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `IN6a` (context_only), `IN6b` (suggestive).
- References: [viginum_pk](#source-viginum-pk), [dfrlab_pravda](#source-dfrlab-pravda).

### IN7: Mass-registered domain cohort and templated sites

- Kind: `ownership`. Collector: `rdap + crt.sh + corpus.py`.
- Registry fields: `ownership.rdap.created`, `ownership.cert_siblings`, `technical.ct_history.n_subdomains`, `screenshot_near_duplicate_sites`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `IN7a` (suggestive), `IN7b` (context_only).
- References: [viginum_pk](#source-viginum-pk), [disinfolab_dg](#source-disinfolab-dg).

### IN8: Built for machines, not readers (LLM grooming): volume without audience or monetisation

- Kind: `behaviour`. Collector: `browser + sitefetch`.
- Registry fields: `declared_vs_observed.ads_txt.present`, `network.n_tracking_vendors`, `content.cadence.items_per_day`.
- Current policy: `registry_context_no_predicate`; enabled roles: none.
- References: [asp_pk](#source-asp-pk), [dfrlab_wiki](#source-dfrlab-wiki).

## phishing (9 signals)

### PH1: Brand impersonation: brand in title or logo, domain not owned by the brand; lookalike or punycode host

- Kind: `content`. Collector: `analyze.phishing`.
- Registry fields: `phishing.brand_domain_mismatch`, `phishing.brand_in_hostname_not_owner`, `phishing.punycode`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `PH1a` (context_only), `PH1b` (context_only; disabled), `PH1c` (suggestive).
- References: [cantina](#source-cantina), [agten15](#source-agten15), [apwg](#source-apwg).

### PH2: Credential, payment or seed-phrase collection forms

- Kind: `content`. Collector: `html + browser forms`.
- Registry fields: `phishing.password_inputs`, `phishing.asks_payment`, `phishing.asks_seed_phrase`.
- Current policy: `scoped_predicates`; enabled roles: `scoped_negative_enabler`, `suggestive`.
- Predicate variants: `PH2a` (scoped_negative_enabler), `PH2b` (scoped_negative_enabler), `PH2c` (suggestive).
- References: [cantina](#source-cantina), [apwg](#source-apwg).

### PH3: Credential exfiltration endpoints (external form action, PHP mailers, Telegram bot API, form backends)

- Kind: `behaviour`. Collector: `browser.requests + forms`.
- Registry fields: `phishing.external_form_actions`, `phishing.form_actions_php_or_telegram`, `network.exfil_risk_endpoints`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `scoped_negative_enabler`.
- Predicate variants: `PH3a` (scoped_negative_enabler), `PH3b` (context_only), `PH3c` (scoped_negative_enabler).
- References: [oest20](#source-oest20).

### PH4: Fresh infrastructure: young domain, first certificate days ago, no archive history

- Kind: `infra`. Collector: `rdap + crt.sh + wayback`.
- Registry fields: `ownership.rdap.domain_age_days`, `technical.ct_history.first_cert_age_days`, `content.wayback_first_seen_age_days`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `PH4` (context_only).
- References: [oest20](#source-oest20), [apwg](#source-apwg).

### PH5: Abused free hosting or site builders

- Kind: `infra`. Collector: `lexical`.
- Registry fields: `technical.free_hosting_platform`.
- Current policy: `scoped_predicates`; enabled roles: `scoped_negative_enabler`.
- Predicate variants: `PH5` (scoped_negative_enabler).
- References: [apwg](#source-apwg), [oest20](#source-oest20).

### PH6: Hotlinked brand assets loaded from the real brand's domain

- Kind: `behaviour`. Collector: `browser.requests`.
- Registry fields: `phishing.hotlinked_brand_resources`.
- Current policy: `scoped_predicates`; enabled roles: `suggestive`.
- Predicate variants: `PH6` (suggestive).
- References: [cantina](#source-cantina).

### PH7: OAuth consent and wallet-drainer lures

- Kind: `content`. Collector: `html + browser`.
- Registry fields: `phishing.oauth_consent_links`, `phishing.wallet_connect`, `network.crypto_rpc_calls`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `scoped_negative_enabler`.
- Predicate variants: `PH7a` (scoped_negative_enabler), `PH7b` (context_only).
- References: [ms_consent](#source-ms-consent).

### PH8: Obfuscation and anti-analysis (atob/eval, right-click disabled)

- Kind: `behaviour`. Collector: `html + init script`.
- Registry fields: `phishing.obfuscation.static_atob_eval`, `phishing.right_click_disabled`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `PH8a` (context_only), `PH8b` (context_only).
- References: [oest20](#source-oest20).

### PH9: Weak mail and DNS hygiene for a site that claims to be a brand

- Kind: `infra`. Collector: `DoH`.
- Registry fields: `technical.email_auth.dmarc`, `technical.email_auth.has_mx`.
- Current policy: `registry_context_no_predicate`; enabled roles: none.
- References: [apwg](#source-apwg).

## action_lure (6 signals)

### AL1: Fake verification or CAPTCHA with paste-and-run instructions (Win+R, Ctrl+V)

- Kind: `content`. Collector: `lure_features`.
- Registry fields: `agent.lure.fake_captcha_with_command`, `agent.lure.ui_instruction_hits`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `AL1a` (suggestive), `AL1b` (context_only).
- References: [pp_clickfix](#source-pp-clickfix), [ms_clickfix](#source-ms-clickfix), [hhs_clickfix](#source-hhs-clickfix).

### AL2: Clipboard writes of shell commands (powershell, mshta, curl | bash)

- Kind: `behaviour`. Collector: `browser init script + static html`.
- Registry fields: `agent.runtime.clipboard_writes`, `agent.lure.clipboard_write_js`, `agent.lure.cmd_outside_code`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `direct`.
- Predicate variants: `AL2a` (direct), `AL2b` (context_only).
- References: [pp_clickfix](#source-pp-clickfix), [ms_clickfix](#source-ms-clickfix).

### AL3: Executable or script download links, especially off-site

- Kind: `content`. Collector: `lure_features`.
- Registry fields: `agent.lure.exec_links`, `agent.lure.ext_host_exec_links`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `AL3` (context_only).
- References: [hhs_clickfix](#source-hhs-clickfix).

### AL4: Injected loader on a compromised site (blockchain RPC fetch, unknown third-party script)

- Kind: `behaviour`. Collector: `browser.requests`.
- Registry fields: `network.crypto_rpc_calls`, `network.unknown_third_party_domains`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `AL4` (context_only).
- References: [guardio_etherhiding](#source-guardio-etherhiding), [ms_clickfix](#source-ms-clickfix).

### AL5: Poisoned llms.txt or agent instructions that ask an agent to run commands

- Kind: `declared`. Collector: `sitefetch`.
- Registry fields: `agent.llms_txt.cmd_hits`, `agent.llms_txt.exec_links`.
- Current policy: `scoped_predicates`; enabled roles: `suggestive`.
- Predicate variants: `AL5` (suggestive).
- References: [owasp_llm01](#source-owasp-llm01).

### AL6: Disposable attacker infrastructure (young domain, one-year or lapsed registration, no certificate, no history)

- Kind: `infra`. Collector: `rdap + crt.sh + wayback`.
- Registry fields: `ownership.rdap.domain_age_days`, `ownership.rdap.registration_term_days`, `ownership.rdap.expires_in_days`, `technical.ct_history.n_certs`, `content.wayback.n_months`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `AL6a` (context_only), `AL6b` (context_only).
- References: [clickfixreport](#source-clickfixreport), [ms_clickfix](#source-ms-clickfix).

## scam_commerce (9 signals)

### SC1: Implausible prices and pressure (steep discounts, countdowns, low stock)

- Kind: `content`. Collector: `analyze.commerce`.
- Registry fields: `commerce.discount_pct_max`, `commerce.n_discounts_ge_50`, `commerce.urgency_hits`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `SC1a` (context_only), `SC1b` (context_only).
- References: [vz_fakeshop](#source-vz-fakeshop), [carpineto17](#source-carpineto17), [scamadviser](#source-scamadviser).

### SC2: Missing or inconsistent legal identity (no imprint, registration number, free-mail contact, schema.org name absent)

- Kind: `declared`. Collector: `sitefetch subpages`.
- Registry fields: `content.contact.company_reg_numbers`, `content.contact.free_mail_contact`, `content.editorial.contact_page`, `declared_vs_observed.schema_org.name_on_page`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `scoped_negative_enabler`.
- Predicate variants: `SC2a` (context_only), `SC2b` (scoped_negative_enabler).
- References: [vz_fakeshop](#source-vz-fakeshop), [scamadviser](#source-scamadviser).

### SC3: Young or short-term domain, hidden registrant

- Kind: `infra`. Collector: `rdap`.
- Registry fields: `ownership.rdap.domain_age_days`, `ownership.rdap.privacy_registrant`, `ownership.rdap.expires_in_days`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `SC3a` (context_only), `SC3b` (context_only).
- References: [scamadviser](#source-scamadviser), [srlabs_bogus](#source-srlabs-bogus).

### SC4: Payment that is hard to reverse, or claimed payment brands never loaded

- Kind: `behaviour`. Collector: `browser.requests + text`.
- Registry fields: `commerce.payment_processors_observed`, `commerce.bank_transfer_only_cues`, `commerce.crypto_payment_mentions`, `commerce.payment_brands_claimed`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `SC4a` (context_only), `SC4b` (context_only).
- References: [vz_fakeshop](#source-vz-fakeshop), [srlabs_bogus](#source-srlabs-bogus).

### SC5: Clone family: shared templates, bundles, images and IDs across shops

- Kind: `coordination`. Collector: `corpus.py`.
- Registry fields: `similarity.clone_cluster_sites`, `links.n_sites_sharing_bundle`, `links.n_sites_sharing_tracking_id`, `screenshot_near_duplicate_sites`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`, `suggestive`.
- Predicate variants: `SC5a` (suggestive), `SC5b` (context_only).
- Eligibility: Only eligible for non-context scoring when commerce.storefront is explicitly True; otherwise context_only under training_targets.py.
- References: [srlabs_bogus](#source-srlabs-bogus), [carpineto17](#source-carpineto17).

### SC6: Trust badges that do not link to a verifier

- Kind: `content`. Collector: `browser.dom`.
- Registry fields: `commerce.trust_badges.badges_without_verifier_link`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `SC6` (context_only).
- References: [scamadviser](#source-scamadviser), [vz_fakeshop](#source-vz-fakeshop).

### SC7: Missing or boilerplate returns policy

- Kind: `declared`. Collector: `sitefetch terms page`.
- Registry fields: `commerce.return_policy_page`, `commerce.return_window_days`.
- Current policy: `scoped_predicates`; enabled roles: `scoped_negative_enabler`.
- Predicate variants: `SC7` (scoped_negative_enabler).
- References: [vz_fakeshop](#source-vz-fakeshop).

### SC8: Expired-domain reuse: dormant history then a new shop

- Kind: `infra`. Collector: `wayback`.
- Registry fields: `content.wayback.dormant_then_active`, `content.wayback.n_content_changes`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `SC8` (context_only).
- References: [srlabs_bogus](#source-srlabs-bogus), [scamadviser](#source-scamadviser).

### SC9: Shared server with many unrelated shops

- Kind: `infra`. Collector: `dns + corpus.py`.
- Registry fields: `links.n_sites_sharing_ip`, `technical.hosting.asn_org`.
- Current policy: `scoped_predicates`; enabled roles: `context_only`.
- Predicate variants: `SC9` (context_only).
- References: [scamadviser](#source-scamadviser), [srlabs_bogus](#source-srlabs-bogus).

## Cross-cutting declared-versus-observed checks

Context checks shared across the evidence pipeline, not additional trained output heads.

### DV1: ads.txt DIRECT sellers missing from or mismatched in SSP sellers.json

- Fields: `declared_vs_observed.ads_txt.sellers_check.inconsistency_rate`, `declared_vs_observed.ads_txt.sellers_check.domain_mismatch_rate`.
- References: [iab_adstxt](#source-iab-adstxt), [iab_sellers](#source-iab-sellers).

### DV2: Ad calls observed without an ads.txt

- Fields: `declared_vs_observed.ads_txt.ads_seen_but_no_ads_txt`.
- References: [iab_adstxt](#source-iab-adstxt).

### DV3: Consent platform present but tracking fires before consent

- Fields: `declared_vs_observed.consent.integrity_violation`, `declared_vs_observed.consent.tracking_requests_before_consent`.
- References: [iab_tcf](#source-iab-tcf), [matte20](#source-matte20).

### DV4: Trackers observed that the privacy policy does not name

- Fields: `declared_vs_observed.privacy_policy.undeclared_ratio`.
- References: [englehardt16](#source-englehardt16).

### DV5: Fingerprinting API use

- Fields: `network.fingerprinting_api_calls`.
- References: [englehardt16](#source-englehardt16).

## Roadmap only: agent_cloaking

These are not a sixth output head in the trained v5 model.

### AC1: Different content for agents than for people (crawler vs rendered, markdown for agents)

- Fields: `agent.ua_differential.jaccard_static_vs_rendered`.
- Collector: `sitefetch vs browser`.
- References: [digiday_time](#source-digiday-time).

### AC2: Agent-only headers or structured data

- Fields: `technical.server.x_powered_by`.
- Collector: `browser.main_headers`.
- References: [digiday_time](#source-digiday-time).

### AC3: Selective AI-bot blocking in robots.txt

- Fields: `declared_vs_observed.robots_txt.ai_bots_fully_disallowed`.
- Collector: `sitefetch`.
- References: [digiday_time](#source-digiday-time).

## Source references

The references below document the signal rationale. Their inclusion is not proof that the collector or model achieves the results of the cited work.

### Source agten15

[Agten et al., Seven Months' Worth of Mistakes: typosquatting (NDSS 2015)](https://www.ndss-symposium.org/ndss2015/ndss-2015-programme/seven-months-worth-mistakes-longitudinal-study-typosquatting-abuse/)

### Source apwg

[APWG Phishing Activity Trends Reports](https://apwg.org/trendsreports/)

### Source asp-pk

[American Sunlight Project, Portal Kombat / Pravda database](https://www.americansunlight.org/portal-kombat-pravda-database)

### Source bellingcat-ga

[Bellingcat, Unveiling hidden connections with Google Analytics IDs (2015)](https://www.bellingcat.com/resources/how-tos/2015/07/23/unveiling-hidden-connections-with-google-analytics-ids/)

### Source brave-unseeable

[Brave, Unseeable prompt injections in agentic browsers (2025)](https://brave.com/blog/unseeable-prompt-injections/)

### Source browsesafe

[Perplexity, BrowseSafe and BrowseSafe-Bench](https://browsesafe.perplexity.ai/about/)

### Source cantina

[Zhang, Hong, Cranor, CANTINA: content-based phishing detection (WWW 2007)](https://dl.acm.org/doi/10.1145/1242572.1242659)

### Source carpineto17

[Carpineto and Romano, Learning to detect fake e-commerce websites (WI 2017)](https://dl.acm.org/doi/10.1145/3106426.3106441)

### Source claimreview

[schema.org ClaimReview; Google Fact Check Tools; Data Commons fact-check feed](https://datacommons.org/factcheck/download)

### Source clickfixreport

[ClickFixReport (CC BY 4.0)](https://clickfixreport.com)

### Source dfrlab-pravda

[DFRLab, Russia's Pravda network expands worldwide (2025)](https://dfrlab.org/2025/02/24/russia-pravda-network-expands-worldwide/)

### Source dfrlab-wiki

[DFRLab, Pravda network content in Wikipedia, LLMs and X (2025)](https://dfrlab.org/2025/03/12/pravda-network-wikipedia-llm-x/)

### Source digiday-time

[Digiday, TIME has started serving ads to AI agents (2026)](https://digiday.com/media/time-has-started-serving-ads-to-ai-agents/)

### Source disinfolab-dg

[EU DisinfoLab, Doppelganger (2022)](https://www.disinfo.eu/doppelganger/)

### Source englehardt16

[Englehardt and Narayanan, Online tracking: a 1-million-site measurement (CCS 2016)](https://dl.acm.org/doi/10.1145/2976749.2978313)

### Source gfc-api

[Google Fact Check Tools API](https://developers.google.com/fact-check/tools/api)

### Source greshake23

[Greshake et al., Not what you've signed up for: indirect prompt injection (2023)](https://arxiv.org/abs/2302.12173)

### Source guardio-etherhiding

[Guardio Labs, EtherHiding: malicious code in smart contracts (2023)](https://labs.guard.io/etherhiding-hiding-web2-malicious-code-in-web3-smart-contracts-65ea78efad16)

### Source hhs-clickfix

[HHS HC3, ClickFix attacks sector alert (TLP:CLEAR)](https://www.hhs.gov/sites/default/files/clickfix-attacks-sector-alert-tlpclear.pdf)

### Source iab-adstxt

[IAB Tech Lab ads.txt](https://iabtechlab.com/ads-txt/)

### Source iab-sellers

[IAB Tech Lab sellers.json](https://iabtechlab.com/sellers-json/)

### Source iab-tcf

[IAB Europe Transparency and Consent Framework](https://iabeurope.eu/transparency-consent-framework/)

### Source matte20

[Matte, Bielova, Santos, Do cookie banners respect my choice? (IEEE S&P 2020)](https://arxiv.org/abs/1911.09964)

### Source meta-cib

[Meta, Adversarial threat reports (coordinated inauthentic behaviour)](https://transparency.meta.com/metasecurity/threat-reporting)

### Source ms-clickfix

[Microsoft Threat Intelligence, Think before you ClickFix (2025)](https://www.microsoft.com/en-us/security/blog/2025/08/21/think-before-you-clickfix-analyzing-the-clickfix-social-engineering-technique/)

### Source ms-consent

[Microsoft Entra, Protect against consent phishing](https://learn.microsoft.com/en-us/entra/identity/enterprise-apps/protect-against-consent-phishing)

### Source newsguard-pravda

[NewsGuard Reality Check, A well-funded Moscow-based global network (2025)](https://www.newsguardrealitycheck.com/p/a-well-funded-moscow-based-global)

### Source oest20

[Oest et al., Sunrise to Sunset: phishing campaign lifecycle (USENIX Security 2020)](https://www.usenix.org/conference/usenixsecurity20/presentation/oest-sunrise)

### Source owasp-llm01

[OWASP GenAI, LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/)

### Source pp-clickfix

[Proofpoint, ClickFix social engineering technique floods threat landscape (2024)](https://www.proofpoint.com/us/blog/threat-insight/security-brief-clickfix-social-engineering-technique-floods-threat-landscape)

### Source rehberger-spaiware

[Johann Rehberger, persistent memory injection / exfiltration (2024)](https://embracethered.com/blog/posts/2024/chatgpt-macos-app-persistent-data-exfiltration/)

### Source scamadviser

[ScamAdviser, Algorithm explainer (2026)](https://www.scamadviser.com/articles/scamadviser-algorithm-explainer)

### Source srlabs-bogus

[SRLabs, BogusBazaar fake-shop network (2024)](https://www.srlabs.de/blog-post/bogusbazaar)

### Source viginum-pk

[VIGINUM (SGDSN), Portal Kombat report (2024)](https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse)

### Source vz-fakeshop

[Verbraucherzentrale, Fakeshop-Finder](https://www.verbraucherzentrale.de/fakeshopfinder-71560)

### Source willison-trifecta

[Simon Willison, The lethal trifecta for AI agents (2025)](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/)

## Source snapshot integrity

- `evidence/signatures.py`: `f2e742faad0bd46703fb07d582854b1fa8693242032dd81a711e3ab13fccff77`
- `evidence/predicates_v3.yaml`: `b90ac12a1de5bf69d86f822a8f2b65be65c54a97c0710aa7e42998294b59db23`
- `evidence/render_release_v3.py`: `8697a7c79a52bac8df6385f4d3771c363a2303b4a25f6575ceee41fc0b4dc92a`
- `evidence/render_release_v3_1.py`: `e620e0ebdeaebd9f243e4a5dbc331acbe2d88af3c247208a1d7a3e156ebd3a34`
- `evidence/training_targets.py`: `c1fdfe058be0a82495e59f936d518fedc1b6f65b7c62b18bb07ad06831aedbdc`

The JSON companion contains every exact predicate variant, its actual executor fields, visible-fact requirements, effective role, blocking/eligibility status and permitted combinations. No original source, policy, checkpoint or benchmark output was modified.
