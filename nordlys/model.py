"""Nordlys Energi AB - Yacraf-style risk model (all numbers assumed, fictional case).

Identifier families (match the report):
  G goal, A asset, L loss event, C component, V vulnerability,
  TA threat actor, AC abuse case, AS attack step, DP defence package.
"""

# --------------------------------------------------------------------------- business
GOALS = {
    "G1": "Reliable electricity distribution",
    "G2": "Correct metering, billing and market settlement",
    "G3": "Safe, continuous district-heating supply",
    "G4": "Protect customer data and trust",
    "G5": "Regulatory compliance (NIS2, GDPR, Ei)",
    "G6": "Financial stability",
}

# Loss events: p50 / p90 in SEK million (lognormal), goals violated, assets affected
LOSSES = {
    "L1": dict(name="Cyber-induced outage across many substations (>= 12 h)", p50=150, p90=700,
               goals=["G1", "G5", "G6"], assets=["A1"]),
    "L2": dict(name="Ransomware halts billing, meter data and M365 for 2-4 weeks", p50=50, p90=200,
               goals=["G2", "G6"], assets=["A3", "A5"]),
    "L3": dict(name="Mass remote disconnection or bricking of smart meters", p50=80, p90=400,
               goals=["G1", "G2"], assets=["A2", "A1"]),
    "L4": dict(name="Customer personal-data breach", p50=25, p90=120,
               goals=["G4", "G5"], assets=["A6"]),
    "L5": dict(name="Winter district-heating outage (>= 24 h)", p50=15, p90=70,
               goals=["G3", "G6"], assets=["A4"]),
    "L6": dict(name="Manipulation of settlement or billing data", p50=10, p90=40,
               goals=["G2", "G6"], assets=["A3"]),
}

# --------------------------------------------------------------------------- threat
SKILL_CLASSES = {
    "SC1": "IT generic (phishing, VPN abuse, commodity tooling)",
    "SC2": "IT advanced (Active Directory abuse, evasion, OT pivoting)",
    "SC3": "Web and cloud identity attacks",
    "SC4": "Supply-chain and trusted-relationship tradecraft",
    "SC5": "ICS protocol tooling (IEC 104, meter commands)",
    "SC6": "ICS engineering (PLC logic, process knowledge)",
    "SC7": "Insider access (legitimate privileges, domain knowledge)",
}

# k[ta][skill class] = probability the actor has the skill and tooling for a step of that class
THREAT_ACTORS = {
    "TA1": dict(name="Ransomware affiliate", motive="Financial (extortion)",
                k={"SC1": .95, "SC2": .80, "SC3": .50, "SC4": .10, "SC5": .05, "SC6": .02, "SC7": 0.0}),
    "TA2": dict(name="State-aligned APT", motive="Strategic disruption, pre-positioning",
                k={"SC1": .95, "SC2": .95, "SC3": .90, "SC4": .80, "SC5": .90, "SC6": .80, "SC7": .30}),
    "TA3": dict(name="Hacktivist collective", motive="Ideological, publicity",
                k={"SC1": .70, "SC2": .30, "SC3": .50, "SC4": .05, "SC5": .20, "SC6": .30, "SC7": 0.0}),
    "TA4": dict(name="Malicious insider (settlement analyst or admin)", motive="Financial, grievance",
                k={"SC1": .90, "SC2": .50, "SC3": .70, "SC4": .10, "SC5": .30, "SC6": .40, "SC7": 1.0}),
    "TA5": dict(name="Data-theft criminals", motive="Financial (data resale, extortion)",
                k={"SC1": .90, "SC2": .50, "SC3": .90, "SC4": .10, "SC5": 0.0, "SC6": 0.0, "SC7": 0.0}),
}

# --------------------------------------------------------------------------- attack steps
# e: probability the weakness is present and exploitable; d: probability an existing control
# stops or detects the step in time; ttc: median days to carry out the step.
def _s(name, comp, vuln, attack, sc, e, d, ttc):
    return dict(name=name, comp=comp, vuln=vuln, attack=attack, sc=sc, e=e, d=d, ttc=ttc)

STEPS = {
    "AS-01": _s("Spearphishing: credential harvest or malicious attachment to staff", ["C02", "C03"], ["V04"], "T1566", "SC1", .55, .25, 3),
    "AS-02": _s("Exploit unpatched internet-facing SSL VPN gateway", ["C09"], ["V14"], "T1190", "SC2", .20, .30, 2),
    "AS-03": _s("Valid accounts from infostealer logs or password spray", ["C02", "C09"], ["V04"], "T1078", "SC1", .25, .30, 5),
    "AS-04": _s("Credential dumping and Kerberoasting to reach Domain Admin", ["C01"], ["V05"], "T1003, T1558.003", "SC2", .60, .45, 10),
    "AS-05": _s("Locate and delete or encrypt backups", ["C08"], ["V06"], "T1490", "SC1", .75, .20, 4),
    "AS-06": _s("Mass-deploy ransomware to servers via GPO or PsExec", ["C05", "C06", "C07"], ["V05"], "T1486", "SC1", .85, .45, 1),
    "AS-07": _s("Pivot from corporate IT to the OT DMZ jump host with admin credentials", ["C14"], ["V01"], "T1021, T0886", "SC2", .55, .25, 14),
    "AS-08": _s("Reuse local administrator credentials to reach SCADA hosts and engineering workstations", ["C13", "C14", "C18"], ["V02"], "T0859, T1078.003", "SC2", .65, .20, 7),
    "AS-09": _s("Hijack the vendor's trusted VPN session by compromising the vendor", ["C19"], ["V03"], "T1199", "SC4", .35, .15, 45),
    "AS-10": _s("Inject unauthorised IEC 104 commands to open breakers", ["C13", "C15", "C16"], ["V07"], "T0855", "SC5", .80, .10, 5),
    "AS-11": _s("Wipe SCADA/ADMS hosts and disable gateways to delay manual restoration", ["C13", "C15", "C16"], ["V13"], "T0809, T0813", "SC5", .70, .15, 3),
    "AS-12": _s("Gain HES administration through domain single sign-on", ["C10"], ["V05"], "T1078.002", "SC2", .45, .25, 14),
    "AS-13": _s("Issue mass remote-disconnect commands with the fleet-wide key", ["C10", "C11", "C12"], ["V08"], "T0855", "SC5", .70, .10, 2),
    "AS-14": _s("Compromise the vendor firmware build or signing key", ["C20"], ["V11"], "T1195.002", "SC4", .12, .10, 90),
    "AS-15": _s("Push malicious firmware to the meter fleet through the update server", ["C10", "C11", "C20"], ["V11"], "T1195.002, T0857", "SC4", .60, .20, 14),
    "AS-16": _s("Alter register values or tariffs with privileged analyst access", ["C05", "C06"], ["V15"], "T1565.001", "SC7", .80, .35, 20),
    "AS-17": _s("Remove or alter audit records to avoid detection", ["C05", "C06"], ["V13", "V15"], "T1070", "SC7", .60, .30, 10),
    "AS-18": _s("Enumerate customer records via broken object-level authorisation in the portal API", ["C04"], ["V09"], "T1190 (OWASP API1)", "SC3", .25, .50, 10),
    "AS-19": _s("Abuse permissive app consent or stolen tokens to read cloud storage", ["C01", "C04"], ["V10"], "T1528", "SC3", .20, .40, 14),
    "AS-20": _s("Bulk-exfiltrate customer data from portal and cloud storage", ["C04", "C05"], ["V13"], "T1567, T1530", "SC3", .70, .55, 7),
    "AS-21": _s("Exfiltrate billing/CIS data before encryption (double extortion)", ["C05"], ["V13"], "T1567", "SC1", .70, .50, 5),
    "AS-22": _s("Reuse leaked shared vendor VPN credentials", ["C19"], ["V03"], "T1078", "SC1", .30, .15, 14),
    "AS-23": _s("Reach the heating-plant engineering workstation from the vendor session", ["C17", "C18"], ["V01", "V12"], "T0886", "SC2", .60, .15, 10),
    "AS-24": _s("Modify PLC setpoints, stop boilers and suppress alarms", ["C17"], ["V12"], "T0836, T0831", "SC6", .70, .20, 7),
}

# --------------------------------------------------------------------------- attack trees
def AND(*c): return ("AND", list(c))
def OR(*c): return ("OR", list(c))

FOOTHOLD = OR("AS-01", "AS-02", "AS-03")
DOMAIN_ADMIN = AND(FOOTHOLD, "AS-04")

# lam: attack attempts per year; trees map loss event -> tree;
# severity: loss event -> {step: factor applied to the loss if that step FAILS}
ABUSE_CASES = {
    "AC1": dict(ta="TA1", name="Ransomware with double extortion", lam=2.0,
                start="C03/C02 (phishing) or C09 (VPN)", target="C05, C06, C08",
                trees={"L2": AND(DOMAIN_ADMIN, "AS-06"), "L4": AND(DOMAIN_ADMIN, "AS-21")},
                severity={"L2": {"AS-05": 0.35}}),
    "AC2": dict(ta="TA2", name="Grid sabotage through the OT DMZ and SCADA", lam=0.3,
                start="C03/C09 or vendor C19", target="C13, C15",
                trees={"L1": AND(AND(OR(AND(DOMAIN_ADMIN, "AS-07"), "AS-09"), "AS-08"), "AS-10", "AS-11")},
                severity={}),
    "AC3": dict(ta="TA2", name="Smart-meter fleet attack", lam=0.1,
                start="C03/C09 or vendor C20", target="C10, C11",
                trees={"L3": OR(AND(AND(DOMAIN_ADMIN, "AS-12"), "AS-13"), AND("AS-14", "AS-15"))},
                severity={}),
    "AC4": dict(ta="TA5", name="Customer data theft via portal or cloud identity", lam=1.5,
                start="Internet (C04) or cloud identity (C01)", target="C04, C05",
                trees={"L4": AND(OR("AS-18", "AS-19"), "AS-20")}, severity={}),
    "AC5": dict(ta="TA3", name="Heating-plant tampering through vendor access", lam=1.0,
                start="Vendor access C19", target="C17",
                trees={"L5": AND(OR("AS-22", "AS-09"), "AS-23", "AS-24")}, severity={}),
    "AC6": dict(ta="TA4", name="Insider manipulation of settlement data", lam=0.2,
                start="Insider with C05/C06 rights", target="C05, C06",
                trees={"L6": AND("AS-16", "AS-17")}, severity={}),
}

# --------------------------------------------------------------------------- defence packages
# steps: residual multiplier on the step's PoS (1.0 = no effect); loss: residual multiplier on loss
# cost_once and cost_year in SEK million; ramp = share of 3-year benefit actually realised.
def _dp(name, once, year, steps, loss=None, ramp=0.9, addresses=()):
    return dict(name=name, once=once, year=year, steps=steps, loss=loss or {}, ramp=ramp,
                addresses=list(addresses))

DEFENCES = {
    "DP1": _dp("Phishing-resistant MFA, conditional access, PIM for admins", 6, 2.0,
               {"AS-01": .6, "AS-03": .15, "AS-19": .3}, addresses=["V04", "V10"]),
    "DP2": _dp("AD tiering, LAPS, gMSA, Credential Guard", 9, 1.5,
               {"AS-04": .35, "AS-08": .4, "AS-06": .7}, addresses=["V05", "V02"]),
    "DP3": _dp("OT segmentation and privileged vendor access (JIT, MFA, recording)", 14, 2.5,
               {"AS-07": .25, "AS-09": .5, "AS-22": .1, "AS-23": .3, "AS-08": .6},
               addresses=["V01", "V03", "V02"]),
    "DP4": _dp("Immutable offline backups and tested recovery", 5, 1.0,
               {"AS-05": .1}, loss={"L2": .7}, addresses=["V06"]),
    "DP5": _dp("OT network monitoring and 24/7 managed SOC", 10, 6.0,
               {"AS-04": .7, "AS-06": .6, "AS-07": .6, "AS-10": .5, "AS-11": .6, "AS-12": .6,
                "AS-13": .5, "AS-20": .6, "AS-21": .5, "AS-24": .6},
               loss={"L1": .85, "L2": .85, "L3": .9}, addresses=["V13"]),
    "DP6": _dp("Authenticated, encrypted SCADA protocols (IEC 62351 gateways)", 40, 3.0,
               {"AS-10": .2}, ramp=0.4, addresses=["V07"]),
    "DP7": _dp("Meter key diversification and dual control for mass commands", 12, 1.0,
               {"AS-13": .1, "AS-15": .4, "AS-12": .8}, addresses=["V08", "V11"]),
    "DP8": _dp("Edge-device patch SLA and attack-surface management", 2, 1.0,
               {"AS-02": .25}, addresses=["V14"]),
    "DP9": _dp("Portal application security (object-level authorisation, testing, WAF)", 3, 1.2,
               {"AS-18": .2, "AS-20": .8}, addresses=["V09"]),
    "DP10": _dp("Segregation of duties and integrity monitoring on settlement data", 2, 0.8,
                {"AS-16": .35, "AS-17": .3}, addresses=["V15"]),
    "DP11": _dp("Heating-plant hardening (credential rotation, workstation replacement)", 7, 0.8,
                {"AS-24": .3, "AS-23": .5}, addresses=["V12"]),
}

HORIZON_YEARS = 3
