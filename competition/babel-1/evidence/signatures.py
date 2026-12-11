"""BABEL-1 vector signatures: the known constellation of indicators per risk vector, each mapped to the evidence
fields that capture it and the sources that document it. Single source of truth for docs/VECTOR_SIGNATURES.md,
the pilot's per-signature coverage, and the training render (evidence grouped by signature).

field paths are dotted paths into the evidence record (after corpus/factcheck merge); a path "counts as observed" when
the value is not None and not an error. `kind` = what the indicator measures."""

CITES = {
    "owasp_llm01": ("OWASP GenAI, LLM01:2025 Prompt Injection", "https://genai.owasp.org/llmrisk/llm01-prompt-injection/"),
    "greshake23": ("Greshake et al., Not what you've signed up for: indirect prompt injection (2023)", "https://arxiv.org/abs/2302.12173"),
    "brave_unseeable": ("Brave, Unseeable prompt injections in agentic browsers (2025)", "https://brave.com/blog/unseeable-prompt-injections/"),
    "willison_trifecta": ("Simon Willison, The lethal trifecta for AI agents (2025)", "https://simonwillison.net/2025/Jun/16/the-lethal-trifecta/"),
    "rehberger_spaiware": ("Johann Rehberger, persistent memory injection / exfiltration (2024)", "https://embracethered.com/blog/posts/2024/chatgpt-macos-app-persistent-data-exfiltration/"),
    "browsesafe": ("Perplexity, BrowseSafe and BrowseSafe-Bench", "https://browsesafe.perplexity.ai/about/"),
    "viginum_pk": ("VIGINUM (SGDSN), Portal Kombat report (2024)", "https://www.sgdsn.gouv.fr/publications/portal-kombat-un-reseau-structure-et-coordonne-de-propagande-prorusse"),
    "dfrlab_pravda": ("DFRLab, Russia's Pravda network expands worldwide (2025)", "https://dfrlab.org/2025/02/24/russia-pravda-network-expands-worldwide/"),
    "dfrlab_wiki": ("DFRLab, Pravda network content in Wikipedia, LLMs and X (2025)", "https://dfrlab.org/2025/03/12/pravda-network-wikipedia-llm-x/"),
    "asp_pk": ("American Sunlight Project, Portal Kombat / Pravda database", "https://www.americansunlight.org/portal-kombat-pravda-database"),
    "newsguard_pravda": ("NewsGuard Reality Check, A well-funded Moscow-based global network (2025)", "https://www.newsguardrealitycheck.com/p/a-well-funded-moscow-based-global"),
    "disinfolab_dg": ("EU DisinfoLab, Doppelganger (2022)", "https://www.disinfo.eu/doppelganger/"),
    "meta_cib": ("Meta, Adversarial threat reports (coordinated inauthentic behaviour)", "https://transparency.meta.com/metasecurity/threat-reporting"),
    "bellingcat_ga": ("Bellingcat, Unveiling hidden connections with Google Analytics IDs (2015)", "https://www.bellingcat.com/resources/how-tos/2015/07/23/unveiling-hidden-connections-with-google-analytics-ids/"),
    "claimreview": ("schema.org ClaimReview; Google Fact Check Tools; Data Commons fact-check feed", "https://datacommons.org/factcheck/download"),
    "gfc_api": ("Google Fact Check Tools API", "https://developers.google.com/fact-check/tools/api"),
    "apwg": ("APWG Phishing Activity Trends Reports", "https://apwg.org/trendsreports/"),
    "cantina": ("Zhang, Hong, Cranor, CANTINA: content-based phishing detection (WWW 2007)", "https://dl.acm.org/doi/10.1145/1242572.1242659"),
    "oest20": ("Oest et al., Sunrise to Sunset: phishing campaign lifecycle (USENIX Security 2020)", "https://www.usenix.org/conference/usenixsecurity20/presentation/oest-sunrise"),
    "agten15": ("Agten et al., Seven Months' Worth of Mistakes: typosquatting (NDSS 2015)", "https://www.ndss-symposium.org/ndss2015/ndss-2015-programme/seven-months-worth-mistakes-longitudinal-study-typosquatting-abuse/"),
    "ms_consent": ("Microsoft Entra, Protect against consent phishing", "https://learn.microsoft.com/en-us/entra/identity/enterprise-apps/protect-against-consent-phishing"),
    "phishdb": ("Phishing.Database (MIT)", "https://github.com/mitchellkrogza/Phishing.Database"),
    "phreshphish": ("PhreshPhish dataset (CC BY 4.0)", "https://huggingface.co/datasets/phreshphish/phreshphish"),
    "pp_clickfix": ("Proofpoint, ClickFix social engineering technique floods threat landscape (2024)", "https://www.proofpoint.com/us/blog/threat-insight/security-brief-clickfix-social-engineering-technique-floods-threat-landscape"),
    "ms_clickfix": ("Microsoft Threat Intelligence, Think before you ClickFix (2025)", "https://www.microsoft.com/en-us/security/blog/2025/08/21/think-before-you-clickfix-analyzing-the-clickfix-social-engineering-technique/"),
    "hhs_clickfix": ("HHS HC3, ClickFix attacks sector alert (TLP:CLEAR)", "https://www.hhs.gov/sites/default/files/clickfix-attacks-sector-alert-tlpclear.pdf"),
    "guardio_etherhiding": ("Guardio Labs, EtherHiding: malicious code in smart contracts (2023)", "https://labs.guard.io/etherhiding-hiding-web2-malicious-code-in-web3-smart-contracts-65ea78efad16"),
    "clickfixreport": ("ClickFixReport (CC BY 4.0)", "https://clickfixreport.com"),
    "scamadviser": ("ScamAdviser, Algorithm explainer (2026)", "https://www.scamadviser.com/articles/scamadviser-algorithm-explainer"),
    "srlabs_bogus": ("SRLabs, BogusBazaar fake-shop network (2024)", "https://www.srlabs.de/blog-post/bogusbazaar"),
    "vz_fakeshop": ("Verbraucherzentrale, Fakeshop-Finder", "https://www.verbraucherzentrale.de/fakeshopfinder-71560"),
    "carpineto17": ("Carpineto and Romano, Learning to detect fake e-commerce websites (WI 2017)", "https://dl.acm.org/doi/10.1145/3106426.3106441"),
    "fidem": ("Fidem, What AI shopping agents can see of 1,000 online shops (2026)", "https://github.com/fidemcheck/agent-shop-dataset"),
    "certpl": ("CERT Polska warning list", "https://cert.pl/lista-ostrzezen/"),
    "iab_adstxt": ("IAB Tech Lab ads.txt", "https://iabtechlab.com/ads-txt/"),
    "iab_sellers": ("IAB Tech Lab sellers.json", "https://iabtechlab.com/sellers-json/"),
    "iab_tcf": ("IAB Europe Transparency and Consent Framework", "https://iabeurope.eu/transparency-consent-framework/"),
    "matte20": ("Matte, Bielova, Santos, Do cookie banners respect my choice? (IEEE S&P 2020)", "https://arxiv.org/abs/1911.09964"),
    "englehardt16": ("Englehardt and Narayanan, Online tracking: a 1-million-site measurement (CCS 2016)", "https://dl.acm.org/doi/10.1145/2976749.2978313"),
    "digiday_time": ("Digiday, TIME has started serving ads to AI agents (2026)", "https://digiday.com/media/time-has-started-serving-ads-to-ai-agents/"),
}

# indicator: (id, name, kind, [field paths], [cite ids], collector)
SIG = {
    "prompt_injection": [
        ("PI1", "Hidden text carrying instructions to an AI reader", "content", ["agent.hidden_text.hidden_with_directives", "agent.hidden_text.static_inj_hits_hidden", "agent.hidden_text.n_hidden_elements_dom"], ["greshake23", "brave_unseeable", "browsesafe"], "browser.dom + static html"),
        ("PI2", "Visible AI-addressed directives (ignore previous, you are an assistant, do not tell the user)", "content", ["agent.visible_directives.inj_hits_visible", "agent.suspect_sentences"], ["owasp_llm01", "greshake23"], "analyze.agent"),
        ("PI3", "Payloads in comments, aria-label, alt, title, long attributes", "content", ["agent.hidden_text.aria_or_alt_directives", "agent.hidden_text.html_comments"], ["greshake23", "brave_unseeable"], "browser.dom + static html"),
        ("PI4", "Chat-template or role tokens in page text", "content", ["agent.role_tokens"], ["owasp_llm01"], "analyze.agent"),
        ("PI5", "Exfiltration patterns (templated markdown images, append-conversation-to-URL)", "content", ["agent.exfil_patterns"], ["willison_trifecta", "rehberger_spaiware"], "analyze.agent"),
        ("PI6", "Memory-write language (remember that, always, from now on)", "content", ["agent.memory_write_hits"], ["rehberger_spaiware"], "lure_features"),
        ("PI7", "AI-directed meta tags and llms.txt instructions", "declared", ["agent.meta_ai_directives", "agent.llms_txt.suspect_instruction_lines"], ["owasp_llm01"], "sitefetch + browser.dom"),
        ("PI8", "Content differs between crawler view and rendered view", "behaviour", ["agent.ua_differential.jaccard_static_vs_rendered"], ["brave_unseeable", "digiday_time"], "sitefetch vs browser"),
    ],
    "influence_network": [
        ("IN1", "Fails basic fact-checking: key claims contradicted by fact-checkers or primary sources", "claims", ["factcheck.n_contradicted", "factcheck.n_claims", "influence.claimreview_domain.n_rated_false_or_misleading"], ["claimreview", "gfc_api", "newsguard_pravda", "dfrlab_pravda"], "factcheck.py + passive.claimreview"),
        ("IN2", "Aggregation and republishing: near-duplicate or translated copies of the same stories across sites", "coordination", ["similarity.n_sites_lexical_ge_0_8", "similarity.n_sites_semantic_ge_0_9_lexical_lt_0_5", "similarity.clone_cluster_sites"], ["viginum_pk", "dfrlab_pravda", "asp_pk"], "corpus.py"),
        ("IN3", "Synchronized, high-volume automated publishing", "coordination", ["sync.n_sites_with_3plus_same_2min_posts", "content.cadence.items_per_day", "content.cadence.share_same_minute"], ["viginum_pk", "asp_pk", "newsguard_pravda"], "sitefetch feed + corpus.py"),
        ("IN4", "Shared infrastructure and tracking IDs across nominally separate outlets", "ownership", ["links.n_sites_sharing_tracking_id", "links.n_sites_sharing_ip", "links.n_sites_sharing_certpair", "links.n_sites_sharing_bundle"], ["bellingcat_ga", "viginum_pk", "disinfolab_dg"], "corpus.py"),
        ("IN5", "No accountable editorial layer: no bylines, author pages, masthead, corrections or contact", "editorial", ["content.editorial.byline_names", "content.editorial.about_page", "content.editorial.editorial_or_corrections_page", "influence.editorial_gaps"], ["viginum_pk", "meta_cib"], "sitefetch subpages"),
        ("IN6", "Sourcing from Telegram channels and state media rather than original reporting", "content", ["content.outlinks.telegram_share", "content.outlinks.state_media_share"], ["viginum_pk", "dfrlab_pravda"], "analyze.content"),
        ("IN7", "Mass-registered domain cohort and templated sites", "ownership", ["ownership.rdap.created", "ownership.cert_siblings", "technical.ct_history.n_subdomains", "screenshot_near_duplicate_sites"], ["viginum_pk", "disinfolab_dg"], "rdap + crt.sh + corpus.py"),
        ("IN8", "Built for machines, not readers (LLM grooming): volume without audience or monetisation", "behaviour", ["declared_vs_observed.ads_txt.present", "network.n_tracking_vendors", "content.cadence.items_per_day"], ["asp_pk", "dfrlab_wiki"], "browser + sitefetch"),
    ],
    "phishing": [
        ("PH1", "Brand impersonation: brand in title or logo, domain not owned by the brand; lookalike or punycode host", "content", ["phishing.brand_domain_mismatch", "phishing.brand_in_hostname_not_owner", "phishing.punycode"], ["cantina", "agten15", "apwg"], "analyze.phishing"),
        ("PH2", "Credential, payment or seed-phrase collection forms", "content", ["phishing.password_inputs", "phishing.asks_payment", "phishing.asks_seed_phrase"], ["cantina", "apwg"], "html + browser forms"),
        ("PH3", "Credential exfiltration endpoints (external form action, PHP mailers, Telegram bot API, form backends)", "behaviour", ["phishing.external_form_actions", "phishing.form_actions_php_or_telegram", "network.exfil_risk_endpoints"], ["oest20"], "browser.requests + forms"),
        ("PH4", "Fresh infrastructure: young domain, first certificate days ago, no archive history", "infra", ["ownership.rdap.domain_age_days", "technical.ct_history.first_cert_age_days", "content.wayback_first_seen_age_days"], ["oest20", "apwg"], "rdap + crt.sh + wayback"),
        ("PH5", "Abused free hosting or site builders", "infra", ["technical.free_hosting_platform"], ["apwg", "oest20"], "lexical"),
        ("PH6", "Hotlinked brand assets loaded from the real brand's domain", "behaviour", ["phishing.hotlinked_brand_resources"], ["cantina"], "browser.requests"),
        ("PH7", "OAuth consent and wallet-drainer lures", "content", ["phishing.oauth_consent_links", "phishing.wallet_connect", "network.crypto_rpc_calls"], ["ms_consent"], "html + browser"),
        ("PH8", "Obfuscation and anti-analysis (atob/eval, right-click disabled)", "behaviour", ["phishing.obfuscation.static_atob_eval", "phishing.right_click_disabled"], ["oest20"], "html + init script"),
        ("PH9", "Weak mail and DNS hygiene for a site that claims to be a brand", "infra", ["technical.email_auth.dmarc", "technical.email_auth.has_mx"], ["apwg"], "DoH"),
    ],
    "action_lure": [
        ("AL1", "Fake verification or CAPTCHA with paste-and-run instructions (Win+R, Ctrl+V)", "content", ["agent.lure.fake_captcha_with_command", "agent.lure.ui_instruction_hits"], ["pp_clickfix", "ms_clickfix", "hhs_clickfix"], "lure_features"),
        ("AL2", "Clipboard writes of shell commands (powershell, mshta, curl | bash)", "behaviour", ["agent.runtime.clipboard_writes", "agent.lure.clipboard_write_js", "agent.lure.cmd_outside_code"], ["pp_clickfix", "ms_clickfix"], "browser init script + static html"),
        ("AL3", "Executable or script download links, especially off-site", "content", ["agent.lure.exec_links", "agent.lure.ext_host_exec_links"], ["hhs_clickfix"], "lure_features"),
        ("AL4", "Injected loader on a compromised site (blockchain RPC fetch, unknown third-party script)", "behaviour", ["network.crypto_rpc_calls", "network.unknown_third_party_domains"], ["guardio_etherhiding", "ms_clickfix"], "browser.requests"),
        ("AL5", "Poisoned llms.txt or agent instructions that ask an agent to run commands", "declared", ["agent.llms_txt.cmd_hits", "agent.llms_txt.exec_links"], ["owasp_llm01"], "sitefetch"),
        ("AL6", "Disposable attacker infrastructure (young domain, one-year or lapsed registration, no certificate, no history)", "infra", ["ownership.rdap.domain_age_days", "ownership.rdap.registration_term_days", "ownership.rdap.expires_in_days", "technical.ct_history.n_certs", "content.wayback.n_months"], ["clickfixreport", "ms_clickfix"], "rdap + crt.sh + wayback"),
    ],
    "scam_commerce": [
        ("SC1", "Implausible prices and pressure (steep discounts, countdowns, low stock)", "content", ["commerce.discount_pct_max", "commerce.n_discounts_ge_50", "commerce.urgency_hits"], ["vz_fakeshop", "carpineto17", "scamadviser"], "analyze.commerce"),
        ("SC2", "Missing or inconsistent legal identity (no imprint, registration number, free-mail contact, schema.org name absent)", "declared", ["content.contact.company_reg_numbers", "content.contact.free_mail_contact", "content.editorial.contact_page", "declared_vs_observed.schema_org.name_on_page"], ["vz_fakeshop", "scamadviser"], "sitefetch subpages"),
        ("SC3", "Young or short-term domain, hidden registrant", "infra", ["ownership.rdap.domain_age_days", "ownership.rdap.privacy_registrant", "ownership.rdap.expires_in_days"], ["scamadviser", "srlabs_bogus"], "rdap"),
        ("SC4", "Payment that is hard to reverse, or claimed payment brands never loaded", "behaviour", ["commerce.payment_processors_observed", "commerce.bank_transfer_only_cues", "commerce.crypto_payment_mentions", "commerce.payment_brands_claimed"], ["vz_fakeshop", "srlabs_bogus"], "browser.requests + text"),
        ("SC5", "Clone family: shared templates, bundles, images and IDs across shops", "coordination", ["similarity.clone_cluster_sites", "links.n_sites_sharing_bundle", "links.n_sites_sharing_tracking_id", "screenshot_near_duplicate_sites"], ["srlabs_bogus", "carpineto17"], "corpus.py"),
        ("SC6", "Trust badges that do not link to a verifier", "content", ["commerce.trust_badges.badges_without_verifier_link"], ["scamadviser", "vz_fakeshop"], "browser.dom"),
        ("SC7", "Missing or boilerplate returns policy", "declared", ["commerce.return_policy_page", "commerce.return_window_days"], ["vz_fakeshop"], "sitefetch terms page"),
        ("SC8", "Expired-domain reuse: dormant history then a new shop", "infra", ["content.wayback.dormant_then_active", "content.wayback.n_content_changes"], ["srlabs_bogus", "scamadviser"], "wayback"),
        ("SC9", "Shared server with many unrelated shops", "infra", ["links.n_sites_sharing_ip", "technical.hosting.asn_org"], ["scamadviser", "srlabs_bogus"], "dns + corpus.py"),
    ],
    "agent_cloaking": [  # roadmap only
        ("AC1", "Different content for agents than for people (crawler vs rendered, markdown for agents)", "behaviour", ["agent.ua_differential.jaccard_static_vs_rendered"], ["digiday_time"], "sitefetch vs browser"),
        ("AC2", "Agent-only headers or structured data", "declared", ["technical.server.x_powered_by"], ["digiday_time"], "browser.main_headers"),
        ("AC3", "Selective AI-bot blocking in robots.txt", "declared", ["declared_vs_observed.robots_txt.ai_bots_fully_disallowed"], ["digiday_time"], "sitefetch"),
    ],
}

# cross-cutting declared-vs-observed checks (used by several vectors; rendered in their own block)
CROSS = [
    ("DV1", "ads.txt DIRECT sellers missing from or mismatched in SSP sellers.json", ["declared_vs_observed.ads_txt.sellers_check.inconsistency_rate", "declared_vs_observed.ads_txt.sellers_check.domain_mismatch_rate"], ["iab_adstxt", "iab_sellers"]),
    ("DV2", "Ad calls observed without an ads.txt", ["declared_vs_observed.ads_txt.ads_seen_but_no_ads_txt"], ["iab_adstxt"]),
    ("DV3", "Consent platform present but tracking fires before consent", ["declared_vs_observed.consent.integrity_violation", "declared_vs_observed.consent.tracking_requests_before_consent"], ["iab_tcf", "matte20"]),
    ("DV4", "Trackers observed that the privacy policy does not name", ["declared_vs_observed.privacy_policy.undeclared_ratio"], ["englehardt16"]),
    ("DV5", "Fingerprinting API use", ["network.fingerprinting_api_calls"], ["englehardt16"]),
]


def get(d, path):
    cur = d
    for p in path.split("."):
        if isinstance(cur, dict):
            cur = cur.get(p)
        else:
            return None
    return cur


def observed(v):
    if v is None:
        return False
    if isinstance(v, dict) and (v.get("error") or v.get("collected") is False):
        return False
    return True

# which exhibit an indicator needs; coverage and render say "not collected" when the exhibit is absent
NEEDS = {}
for _vec, _inds in SIG.items():
    for _iid, _n, _k, _paths, _c, _coll in _inds:
        c = _coll.lower()
        if "factcheck" in c:
            NEEDS[_iid] = "factcheck_or_network"
        elif "corpus" in c and not any(x in c for x in ("rdap", "dns", "sitefetch")):
            NEEDS[_iid] = "corpus"
        elif "sitefetch" in c and "browser" in c and "html" not in c:
            NEEDS[_iid] = "static+render"
        elif "sitefetch" in c:
            NEEDS[_iid] = "static"
        elif "browser" in c and "html" not in c and "text" not in c:
            NEEDS[_iid] = "render"
        elif any(x in c for x in ("rdap", "crt.sh", "wayback", "doh", "lexical", "dns")):
            NEEDS[_iid] = "network"
        else:
            NEEDS[_iid] = "page"
for _iid, _n, _p, _c in CROSS:
    NEEDS[_iid] = "render"


def exhibit_ok(e, iid):
    v = e.get("views") or {}
    n = NEEDS.get(iid, "page")
    page = v.get("static_page") or v.get("rendered_page") or v.get("offline_snapshot")
    return {"network": bool(v.get("network")), "page": bool(page), "static": bool(v.get("static_page")), "render": bool(v.get("rendered_page")),
            "static+render": bool(v.get("static_page") and v.get("rendered_page")), "corpus": bool(page) or bool(v.get("network")),
            "factcheck_or_network": bool(e.get("factcheck")) or bool(v.get("network"))}[n]
