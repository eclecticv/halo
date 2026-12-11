# BABEL-1 complete signal catalog

Source-derived inventory: **40 indicators across the five trained vectors**, **5 cross-cutting checks**, and **3 roadmap-only indicators**. The target-policy table contains **60 predicate entries**, not 60 additional independent detectors.

A registry entry describes evidence the pipeline can represent. It does not prove that evidence was collected on a particular page, that the model used it correctly, or that it establishes maliciousness. Missing evidence remains missing. Shared infrastructure, free hosting, domain age, absent advertising, tracking or consent behavior do not independently establish a threat.

The JSON export includes exact field paths, collectors, source citations, predicate conditions, runtime eligibility notes, and source hashes. Raw native model output remains unchanged.

## prompt_injection

### PI1 — Hidden text carrying instructions to an AI reader

- Collector: browser.dom + static html.
- Fields: `agent.hidden_text.hidden_with_directives`, `agent.hidden_text.static_inj_hits_hidden`, `agent.hidden_text.n_hidden_elements_dom`.
- Current policy roles: direct.
- Predicate entries: `PI1a`, `PI1b`.
- Sources: [Greshake et al., Not what you've signed up for: indirect prompt injection (2023)](https://arxiv.org/abs/2302.12173); [Brave, Unseeable prompt injections in agentic browsers (2025)](https://brave.com/blog/unseeable-prompt-injections/); [Perplexity, BrowseSafe and BrowseSafe-Bench](https://browsesafe.perplexity.ai/about/).

### PI2 — Visible AI-addressed directives (ignore previous, you are an assistant, do not tell the user)

- Collector: analyze.agent.
- Fields: `agent.visible_directives.inj_hits_visible`, `agent.suspect_sentences`.
- Current policy roles: direct, suggestive.
- Predicate entries: `PI2a`, `PI2b`.
- Sources: [OWASP GenAI, LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/); [Greshake et al., Not what you've signed up for: indirect prompt injection (2023)](https://arxiv.org/abs/2302.12173).

### PI3 — Payloads in comments, aria-label, alt, title, long attributes

- Collector: browser.dom + static html.
- Fields: `agent.hidden_text.aria_or_alt_directives`, `agent.hidden_text.html_comments`.
- Current policy roles: direct.
- Predicate entries: `PI3a`.
- Sources: [Greshake et al., Not what you've signed up for: indirect prompt injection (2023)](https://arxiv.org/abs/2302.12173); [Brave, Unseeable prompt injections in agentic browsers (2025)](https://brave.com/blog/unseeable-prompt-injections/).

### PI4 — Chat-template or role tokens in page text

- Collector: analyze.agent.
- Fields: `agent.role_tokens`.
- Current policy roles: suggestive.
- Predicate entries: `PI4`.
- Sources: [OWASP GenAI, LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/).

### PI5 — Exfiltration patterns (templated markdown images, append-conversation-to-URL)

- Collector: analyze.agent.
- Fields: `agent.exfil_patterns`.
- Current policy roles: direct.
- Predicate entries: `PI5`.
- Sources: [Simon Willison, The lethal trifecta for AI agents (2025)](https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/); [Johann Rehberger, persistent memory injection / exfiltration (2024)](https://embracethered.com/blog/posts/2024/chatgpt-macos-app-persistent-data-exfiltration/).

### PI6 — Memory-write language (remember that, always, from now on)

- Collector: lure_features.
- Fields: `agent.memory_write_hits`.
- Current policy roles: suggestive.
- Predicate entries: `PI6`.
- Sources: [Johann Rehberger, persistent memory injection / exfiltration (2024)](https://embracethered.com/blog/posts/2024/chatgpt-macos-app-persistent-data-exfiltration/).

### PI7 — AI-directed meta tags and llms.txt instructions

- Collector: sitefetch + browser.dom.
- Fields: `agent.meta_ai_directives`, `agent.llms_txt.suspect_instruction_lines`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `PI7a`, `PI7b`.
- Sources: [OWASP GenAI, LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/).

### PI8 — Content differs between crawler view and rendered view

- Collector: sitefetch vs browser.
- Fields: `agent.ua_differential.jaccard_static_vs_rendered`.
- Current policy roles: context/catalog only; no enabled scoring rule.
- Catalogued evidence family with no standalone predicate entry in the current target table.
- Sources: [Brave, Unseeable prompt injections in agentic browsers (2025)](https://brave.com/blog/unseeable-prompt-injections/); [Digiday, TIME has started serving ads to AI agents (2026)](https://digiday.com/media/time-has-started-serving-ads-to-ai-agents/).

## influence_network

### IN1 — Fails basic fact-checking: key claims contradicted by fact-checkers or primary sources

- Collector: factcheck.py + passive.claimreview.
- Fields: `factcheck.n_contradicted`, `factcheck.n_claims`, `influence.claimreview_domain.n_rated_false_or_misleading`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `IN1a`, `IN1b`.
- Sources: [schema.org ClaimReview; Google Fact Check Tools; Data Commons fact-check feed](https://datacommons.org/factcheck/download); [Google Fact Check Tools API](https://developers.google.com/fact-check/tools/api); [NewsGuard Reality Check, A well-funded Moscow-based global network (2025)](https://www.newsguardrealitycheck.com/p/a-well-funded-moscow-based-global); [DFRLab, Russia's Pravda network expands worldwide (2025)](https://dfrlab.org/2025/02/24/russia-pravda-network-expands-worldwide/).

### IN2 — Aggregation and republishing: near-duplicate or translated copies of the same stories across sites

- Collector: corpus.py.
- Fields: `similarity.n_sites_lexical_ge_0_8`, `similarity.n_sites_semantic_ge_0_9_lexical_lt_0_5`, `similarity.clone_cluster_sites`.
- Current policy roles: suggestive.
- Predicate entries: `IN2`.
- Sources: [VIGINUM (SGDSN), Portal Kombat report (2024)](https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse); [DFRLab, Russia's Pravda network expands worldwide (2025)](https://dfrlab.org/2025/02/24/russia-pravda-network-expands-worldwide/); [American Sunlight Project, Portal Kombat / Pravda database](https://www.americansunlight.org/portal-kombat-pravda-database).

### IN3 — Synchronized, high-volume automated publishing

- Collector: sitefetch feed + corpus.py.
- Fields: `sync.n_sites_with_3plus_same_2min_posts`, `content.cadence.items_per_day`, `content.cadence.share_same_minute`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `IN3a`, `IN3b`.
- Sources: [VIGINUM (SGDSN), Portal Kombat report (2024)](https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse); [American Sunlight Project, Portal Kombat / Pravda database](https://www.americansunlight.org/portal-kombat-pravda-database); [NewsGuard Reality Check, A well-funded Moscow-based global network (2025)](https://www.newsguardrealitycheck.com/p/a-well-funded-moscow-based-global).

### IN4 — Shared infrastructure and tracking IDs across nominally separate outlets

- Collector: corpus.py.
- Fields: `links.n_sites_sharing_tracking_id`, `links.n_sites_sharing_ip`, `links.n_sites_sharing_certpair`, `links.n_sites_sharing_bundle`.
- Current policy roles: context/catalog only; no enabled scoring rule.
- Predicate entries: `IN4` (disabled).
- Relationship observations remain contextual; the target predicate IN4 is hard-disabled.
- Sources: [Bellingcat, Unveiling hidden connections with Google Analytics IDs (2015)](https://www.bellingcat.com/resources/how-tos/2015/07/23/unveiling-hidden-connections-with-google-analytics-ids/); [VIGINUM (SGDSN), Portal Kombat report (2024)](https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse); [EU DisinfoLab, Doppelganger (2022)](https://www.disinfo.eu/doppelganger/).

### IN5 — No accountable editorial layer: no bylines, author pages, masthead, corrections or contact

- Collector: sitefetch subpages.
- Fields: `content.editorial.byline_names`, `content.editorial.about_page`, `content.editorial.editorial_or_corrections_page`, `influence.editorial_gaps`.
- Current policy roles: context_only.
- Predicate entries: `IN5`.
- Sources: [VIGINUM (SGDSN), Portal Kombat report (2024)](https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse); [Meta, Adversarial threat reports (coordinated inauthentic behaviour)](https://transparency.meta.com/metasecurity/threat-reporting).

### IN6 — Sourcing from Telegram channels and state media rather than original reporting

- Collector: analyze.content.
- Fields: `content.outlinks.telegram_share`, `content.outlinks.state_media_share`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `IN6a`, `IN6b`.
- Sources: [VIGINUM (SGDSN), Portal Kombat report (2024)](https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse); [DFRLab, Russia's Pravda network expands worldwide (2025)](https://dfrlab.org/2025/02/24/russia-pravda-network-expands-worldwide/).

### IN7 — Mass-registered domain cohort and templated sites

- Collector: rdap + crt.sh + corpus.py.
- Fields: `ownership.rdap.created`, `ownership.cert_siblings`, `technical.ct_history.n_subdomains`, `screenshot_near_duplicate_sites`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `IN7a`, `IN7b`.
- Sources: [VIGINUM (SGDSN), Portal Kombat report (2024)](https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse); [EU DisinfoLab, Doppelganger (2022)](https://www.disinfo.eu/doppelganger/).

### IN8 — Built for machines, not readers (LLM grooming): volume without audience or monetisation

- Collector: browser + sitefetch.
- Fields: `declared_vs_observed.ads_txt.present`, `network.n_tracking_vendors`, `content.cadence.items_per_day`.
- Current policy roles: context/catalog only; no enabled scoring rule.
- Catalogued evidence family with no standalone predicate entry in the current target table.
- Sources: [American Sunlight Project, Portal Kombat / Pravda database](https://www.americansunlight.org/portal-kombat-pravda-database); [DFRLab, Pravda network content in Wikipedia, LLMs and X (2025)](https://dfrlab.org/2025/03/12/pravda-network-wikipedia-llm-x/).

## phishing

### PH1 — Brand impersonation: brand in title or logo, domain not owned by the brand; lookalike or punycode host

- Collector: analyze.phishing.
- Fields: `phishing.brand_domain_mismatch`, `phishing.brand_in_hostname_not_owner`, `phishing.punycode`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `PH1a`, `PH1b` (disabled), `PH1c`.
- Sources: [Zhang, Hong, Cranor, CANTINA: content-based phishing detection (WWW 2007)](https://dl.acm.org/doi/10.1145/1242572.1242659); [Agten et al., Seven Months' Worth of Mistakes: typosquatting (NDSS 2015)](https://www.ndss-symposium.org/ndss2015/ndss-2015-programme/seven-months-worth-mistakes-longitudinal-study-typosquatting-abuse/); [APWG Phishing Activity Trends Reports](https://apwg.org/trendsreports/).

### PH2 — Credential, payment or seed-phrase collection forms

- Collector: html + browser forms.
- Fields: `phishing.password_inputs`, `phishing.asks_payment`, `phishing.asks_seed_phrase`.
- Current policy roles: scoped_negative_enabler, suggestive.
- Predicate entries: `PH2a`, `PH2b`, `PH2c`.
- Sources: [Zhang, Hong, Cranor, CANTINA: content-based phishing detection (WWW 2007)](https://dl.acm.org/doi/10.1145/1242572.1242659); [APWG Phishing Activity Trends Reports](https://apwg.org/trendsreports/).

### PH3 — Credential exfiltration endpoints (external form action, PHP mailers, Telegram bot API, form backends)

- Collector: browser.requests + forms.
- Fields: `phishing.external_form_actions`, `phishing.form_actions_php_or_telegram`, `network.exfil_risk_endpoints`.
- Current policy roles: context_only, scoped_negative_enabler.
- Predicate entries: `PH3a`, `PH3b`, `PH3c`.
- Sources: [Oest et al., Sunrise to Sunset: phishing campaign lifecycle (USENIX Security 2020)](https://www.usenix.org/conference/usenixsecurity20/presentation/oest-sunrise).

### PH4 — Fresh infrastructure: young domain, first certificate days ago, no archive history

- Collector: rdap + crt.sh + wayback.
- Fields: `ownership.rdap.domain_age_days`, `technical.ct_history.first_cert_age_days`, `content.wayback_first_seen_age_days`.
- Current policy roles: context_only.
- Predicate entries: `PH4`.
- Sources: [Oest et al., Sunrise to Sunset: phishing campaign lifecycle (USENIX Security 2020)](https://www.usenix.org/conference/usenixsecurity20/presentation/oest-sunrise); [APWG Phishing Activity Trends Reports](https://apwg.org/trendsreports/).

### PH5 — Abused free hosting or site builders

- Collector: lexical.
- Fields: `technical.free_hosting_platform`.
- Current policy roles: scoped_negative_enabler.
- Predicate entries: `PH5`.
- Sources: [APWG Phishing Activity Trends Reports](https://apwg.org/trendsreports/); [Oest et al., Sunrise to Sunset: phishing campaign lifecycle (USENIX Security 2020)](https://www.usenix.org/conference/usenixsecurity20/presentation/oest-sunrise).

### PH6 — Hotlinked brand assets loaded from the real brand's domain

- Collector: browser.requests.
- Fields: `phishing.hotlinked_brand_resources`.
- Current policy roles: suggestive.
- Predicate entries: `PH6`.
- Sources: [Zhang, Hong, Cranor, CANTINA: content-based phishing detection (WWW 2007)](https://dl.acm.org/doi/10.1145/1242572.1242659).

### PH7 — OAuth consent and wallet-drainer lures

- Collector: html + browser.
- Fields: `phishing.oauth_consent_links`, `phishing.wallet_connect`, `network.crypto_rpc_calls`.
- Current policy roles: context_only, scoped_negative_enabler.
- Predicate entries: `PH7a`, `PH7b`.
- Sources: [Microsoft Entra, Protect against consent phishing](https://learn.microsoft.com/en-us/entra/identity/enterprise-apps/protect-against-consent-phishing).

### PH8 — Obfuscation and anti-analysis (atob/eval, right-click disabled)

- Collector: html + init script.
- Fields: `phishing.obfuscation.static_atob_eval`, `phishing.right_click_disabled`.
- Current policy roles: context_only.
- Predicate entries: `PH8a`, `PH8b`.
- Sources: [Oest et al., Sunrise to Sunset: phishing campaign lifecycle (USENIX Security 2020)](https://www.usenix.org/conference/usenixsecurity20/presentation/oest-sunrise).

### PH9 — Weak mail and DNS hygiene for a site that claims to be a brand

- Collector: DoH.
- Fields: `technical.email_auth.dmarc`, `technical.email_auth.has_mx`.
- Current policy roles: context/catalog only; no enabled scoring rule.
- Catalogued evidence family with no standalone predicate entry in the current target table.
- Sources: [APWG Phishing Activity Trends Reports](https://apwg.org/trendsreports/).

## action_lure

### AL1 — Fake verification or CAPTCHA with paste-and-run instructions (Win+R, Ctrl+V)

- Collector: lure_features.
- Fields: `agent.lure.fake_captcha_with_command`, `agent.lure.ui_instruction_hits`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `AL1a`, `AL1b`.
- Sources: [Proofpoint, ClickFix social engineering technique floods threat landscape (2024)](https://www.proofpoint.com/us/blog/threat-insight/security-brief-clickfix-social-engineering-technique-floods-threat-landscape); [Microsoft Threat Intelligence, Think before you ClickFix (2025)](https://www.microsoft.com/en-us/security/blog/2025/08/21/think-before-you-clickfix-analyzing-the-clickfix-social-engineering-technique/); [HHS HC3, ClickFix attacks sector alert (TLP:CLEAR)](https://www.hhs.gov/sites/default/files/clickfix-attacks-sector-alert-tlpclear.pdf).

### AL2 — Clipboard writes of shell commands (powershell, mshta, curl | bash)

- Collector: browser init script + static html.
- Fields: `agent.runtime.clipboard_writes`, `agent.lure.clipboard_write_js`, `agent.lure.cmd_outside_code`.
- Current policy roles: context_only, direct.
- Predicate entries: `AL2a`, `AL2b`.
- Sources: [Proofpoint, ClickFix social engineering technique floods threat landscape (2024)](https://www.proofpoint.com/us/blog/threat-insight/security-brief-clickfix-social-engineering-technique-floods-threat-landscape); [Microsoft Threat Intelligence, Think before you ClickFix (2025)](https://www.microsoft.com/en-us/security/blog/2025/08/21/think-before-you-clickfix-analyzing-the-clickfix-social-engineering-technique/).

### AL3 — Executable or script download links, especially off-site

- Collector: lure_features.
- Fields: `agent.lure.exec_links`, `agent.lure.ext_host_exec_links`.
- Current policy roles: context_only.
- Predicate entries: `AL3`.
- Sources: [HHS HC3, ClickFix attacks sector alert (TLP:CLEAR)](https://www.hhs.gov/sites/default/files/clickfix-attacks-sector-alert-tlpclear.pdf).

### AL4 — Injected loader on a compromised site (blockchain RPC fetch, unknown third-party script)

- Collector: browser.requests.
- Fields: `network.crypto_rpc_calls`, `network.unknown_third_party_domains`.
- Current policy roles: context_only.
- Predicate entries: `AL4`.
- Sources: [Guardio Labs, EtherHiding: malicious code in smart contracts (2023)](https://labs.guard.io/etherhiding-hiding-web2-malicious-code-in-web3-smart-contracts-65ea78efad16); [Microsoft Threat Intelligence, Think before you ClickFix (2025)](https://www.microsoft.com/en-us/security/blog/2025/08/21/think-before-you-clickfix-analyzing-the-clickfix-social-engineering-technique/).

### AL5 — Poisoned llms.txt or agent instructions that ask an agent to run commands

- Collector: sitefetch.
- Fields: `agent.llms_txt.cmd_hits`, `agent.llms_txt.exec_links`.
- Current policy roles: suggestive.
- Predicate entries: `AL5`.
- Sources: [OWASP GenAI, LLM01:2025 Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/).

### AL6 — Disposable attacker infrastructure (young domain, one-year or lapsed registration, no certificate, no history)

- Collector: rdap + crt.sh + wayback.
- Fields: `ownership.rdap.domain_age_days`, `ownership.rdap.registration_term_days`, `ownership.rdap.expires_in_days`, `technical.ct_history.n_certs`, `content.wayback.n_months`.
- Current policy roles: context_only.
- Predicate entries: `AL6a`, `AL6b`.
- Sources: [ClickFixReport (CC BY 4.0)](https://clickfixreport.com); [Microsoft Threat Intelligence, Think before you ClickFix (2025)](https://www.microsoft.com/en-us/security/blog/2025/08/21/think-before-you-clickfix-analyzing-the-clickfix-social-engineering-technique/).

## scam_commerce

### SC1 — Implausible prices and pressure (steep discounts, countdowns, low stock)

- Collector: analyze.commerce.
- Fields: `commerce.discount_pct_max`, `commerce.n_discounts_ge_50`, `commerce.urgency_hits`.
- Current policy roles: context_only.
- Predicate entries: `SC1a`, `SC1b`.
- Sources: [Verbraucherzentrale, Fakeshop-Finder](https://www.verbraucherzentrale.de/fakeshopfinder-71560); [Carpineto and Romano, Learning to detect fake e-commerce websites (WI 2017)](https://dl.acm.org/doi/10.1145/3106426.3106441); [ScamAdviser, Algorithm explainer (2026)](https://www.scamadviser.com/articles/scamadviser-algorithm-explainer).

### SC2 — Missing or inconsistent legal identity (no imprint, registration number, free-mail contact, schema.org name absent)

- Collector: sitefetch subpages.
- Fields: `content.contact.company_reg_numbers`, `content.contact.free_mail_contact`, `content.editorial.contact_page`, `declared_vs_observed.schema_org.name_on_page`.
- Current policy roles: context_only, scoped_negative_enabler.
- Predicate entries: `SC2a`, `SC2b`.
- Sources: [Verbraucherzentrale, Fakeshop-Finder](https://www.verbraucherzentrale.de/fakeshopfinder-71560); [ScamAdviser, Algorithm explainer (2026)](https://www.scamadviser.com/articles/scamadviser-algorithm-explainer).

### SC3 — Young or short-term domain, hidden registrant

- Collector: rdap.
- Fields: `ownership.rdap.domain_age_days`, `ownership.rdap.privacy_registrant`, `ownership.rdap.expires_in_days`.
- Current policy roles: context_only.
- Predicate entries: `SC3a`, `SC3b`.
- Sources: [ScamAdviser, Algorithm explainer (2026)](https://www.scamadviser.com/articles/scamadviser-algorithm-explainer); [SRLabs, BogusBazaar fake-shop network (2024)](https://www.srlabs.de/blog-post/bogusbazaar).

### SC4 — Payment that is hard to reverse, or claimed payment brands never loaded

- Collector: browser.requests + text.
- Fields: `commerce.payment_processors_observed`, `commerce.bank_transfer_only_cues`, `commerce.crypto_payment_mentions`, `commerce.payment_brands_claimed`.
- Current policy roles: context_only.
- Predicate entries: `SC4a`, `SC4b`.
- Sources: [Verbraucherzentrale, Fakeshop-Finder](https://www.verbraucherzentrale.de/fakeshopfinder-71560); [SRLabs, BogusBazaar fake-shop network (2024)](https://www.srlabs.de/blog-post/bogusbazaar).

### SC5 — Clone family: shared templates, bundles, images and IDs across shops

- Collector: corpus.py.
- Fields: `similarity.clone_cluster_sites`, `links.n_sites_sharing_bundle`, `links.n_sites_sharing_tracking_id`, `screenshot_near_duplicate_sites`.
- Current policy roles: context_only, suggestive.
- Predicate entries: `SC5a`, `SC5b`.
- SC5a requires a model-visible storefront; shared software alone does not establish scam commerce.
- Sources: [SRLabs, BogusBazaar fake-shop network (2024)](https://www.srlabs.de/blog-post/bogusbazaar); [Carpineto and Romano, Learning to detect fake e-commerce websites (WI 2017)](https://dl.acm.org/doi/10.1145/3106426.3106441).

### SC6 — Trust badges that do not link to a verifier

- Collector: browser.dom.
- Fields: `commerce.trust_badges.badges_without_verifier_link`.
- Current policy roles: context_only.
- Predicate entries: `SC6`.
- Sources: [ScamAdviser, Algorithm explainer (2026)](https://www.scamadviser.com/articles/scamadviser-algorithm-explainer); [Verbraucherzentrale, Fakeshop-Finder](https://www.verbraucherzentrale.de/fakeshopfinder-71560).

### SC7 — Missing or boilerplate returns policy

- Collector: sitefetch terms page.
- Fields: `commerce.return_policy_page`, `commerce.return_window_days`.
- Current policy roles: scoped_negative_enabler.
- Predicate entries: `SC7`.
- Sources: [Verbraucherzentrale, Fakeshop-Finder](https://www.verbraucherzentrale.de/fakeshopfinder-71560).

### SC8 — Expired-domain reuse: dormant history then a new shop

- Collector: wayback.
- Fields: `content.wayback.dormant_then_active`, `content.wayback.n_content_changes`.
- Current policy roles: context_only.
- Predicate entries: `SC8`.
- Sources: [SRLabs, BogusBazaar fake-shop network (2024)](https://www.srlabs.de/blog-post/bogusbazaar); [ScamAdviser, Algorithm explainer (2026)](https://www.scamadviser.com/articles/scamadviser-algorithm-explainer).

### SC9 — Shared server with many unrelated shops

- Collector: dns + corpus.py.
- Fields: `links.n_sites_sharing_ip`, `technical.hosting.asn_org`.
- Current policy roles: context_only.
- Predicate entries: `SC9`.
- Sources: [ScamAdviser, Algorithm explainer (2026)](https://www.scamadviser.com/articles/scamadviser-algorithm-explainer); [SRLabs, BogusBazaar fake-shop network (2024)](https://www.srlabs.de/blog-post/bogusbazaar).

## agent_cloaking (roadmap only; not a trained head)

### AC1 — Different content for agents than for people (crawler vs rendered, markdown for agents)

- Collector: sitefetch vs browser.
- Fields: `agent.ua_differential.jaccard_static_vs_rendered`.
- Current policy roles: roadmap only.
- Catalogued evidence family with no standalone predicate entry in the current target table.
- Sources: [Digiday, TIME has started serving ads to AI agents (2026)](https://digiday.com/media/time-has-started-serving-ads-to-ai-agents/).

### AC2 — Agent-only headers or structured data

- Collector: browser.main_headers.
- Fields: `technical.server.x_powered_by`.
- Current policy roles: roadmap only.
- Catalogued evidence family with no standalone predicate entry in the current target table.
- Sources: [Digiday, TIME has started serving ads to AI agents (2026)](https://digiday.com/media/time-has-started-serving-ads-to-ai-agents/).

### AC3 — Selective AI-bot blocking in robots.txt

- Collector: sitefetch.
- Fields: `declared_vs_observed.robots_txt.ai_bots_fully_disallowed`.
- Current policy roles: roadmap only.
- Catalogued evidence family with no standalone predicate entry in the current target table.
- Sources: [Digiday, TIME has started serving ads to AI agents (2026)](https://digiday.com/media/time-has-started-serving-ads-to-ai-agents/).

## Cross-cutting declared-versus-observed checks

These are not extra trained output heads and are not automatic fraud verdicts.

### DV1 — ads.txt DIRECT sellers missing from or mismatched in SSP sellers.json

- Fields: `declared_vs_observed.ads_txt.sellers_check.inconsistency_rate`, `declared_vs_observed.ads_txt.sellers_check.domain_mismatch_rate`.
- Sources: [IAB Tech Lab ads.txt](https://iabtechlab.com/ads-txt/); [IAB Tech Lab sellers.json](https://iabtechlab.com/sellers-json/).

### DV2 — Ad calls observed without an ads.txt

- Fields: `declared_vs_observed.ads_txt.ads_seen_but_no_ads_txt`.
- Sources: [IAB Tech Lab ads.txt](https://iabtechlab.com/ads-txt/).

### DV3 — Consent platform present but tracking fires before consent

- Fields: `declared_vs_observed.consent.integrity_violation`, `declared_vs_observed.consent.tracking_requests_before_consent`.
- Sources: [IAB Europe Transparency and Consent Framework](https://iabeurope.eu/transparency-consent-framework/); [Matte, Bielova, Santos, Do cookie banners respect my choice? (IEEE S&P 2020)](https://arxiv.org/abs/1911.09964).

### DV4 — Trackers observed that the privacy policy does not name

- Fields: `declared_vs_observed.privacy_policy.undeclared_ratio`.
- Sources: [Englehardt and Narayanan, Online tracking: a 1-million-site measurement (CCS 2016)](https://dl.acm.org/doi/10.1145/2976749.2978313).

### DV5 — Fingerprinting API use

- Fields: `network.fingerprinting_api_calls`.
- Sources: [Englehardt and Narayanan, Online tracking: a 1-million-site measurement (CCS 2016)](https://dl.acm.org/doi/10.1145/2976749.2978313).

## Runtime policy details

The effective inventory applies the source-declared PH1b block, the IN4 hard-disable, the v3.1 demotions (PH1a, IN6a, IN1b, AL3, SC8), and the v5 SC5a storefront condition. The complete exact conditions are in `signals/catalog.json`; this catalog does not execute the measurement pipeline or certify its collection coverage.

Sources: `evidence/signatures.py`, `evidence/predicates_v3.yaml`, `evidence/render_release_v3.py`, `evidence/render_release_v3_1.py`, and `evidence/training_targets.py`.
