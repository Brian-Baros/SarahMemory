"""--==The SarahMemory Project==--
File: SarahMemoryWorldMatrixFabric_DRAFT.py
Part of the SarahMemory AiOS Governed Cognitive Runtime
Version: v9.1.0a (Enterprise)
Date: 2026-11-01
Time: 10:11:54
Author: © 2025, 2026 Brian Lee Baros. All Rights Reserved.
www.linkedin.com/in/brian-baros-29962a176
https://www.facebook.com/bbaros
brian.baros@sarahmemory.com
'The SarahMemory Companion AI-Bot Platform, SarahMemory AiOS, and all Parts of the SarahMemory Project are property of SOFTDEV0 LLC., & Brian Lee Baros'
https://www.sarahmemory.com
https://api.sarahmemory.com
https://ai.sarahmemory.com
https://store.sarahmemory.com
===============================================================================

Purpose
-------
Non-invasive draft scaffold for the next SarahMemory build-out:

    SarahNet Cognitive Fabric -> AgentFirewall / SMUGCC boundary
    -> SarahMemory World Matrix state -> AvatarPanel / VR HUD packets

This file is intentionally a draft integration layer. It does not replace the
existing SarahMemoryAgentFirewall, SarahMemoryAiFunctions, SarahMemoryAvatar,
SarahMemoryAvatarPanel, SarahMemoryVRHudRenderer, CanvasStudio, AvatarBuilder,
or Blender bootstrap files.

Safety doctrine
---------------
- No third-party model downloads.
- No authentication/subscription/API-key bypass.
- No hidden endpoint reverse engineering.
- No CAPTCHA / anti-bot bypass.
- No physical-world execution authority.
- No robot/device/driver control authority.
- World packets are display/state packets only.
- All external cognitive surfaces must be treated as untrusted until governed by
  AgentFirewall / SMUGCC / TrustRegistry policy.

Core idea
---------
The "world" is the persistent semantic substrate. VR/AR/XR and AvatarPanel are
rendering/perception surfaces. External models are temporary cognitive organs;
SarahMemory retains identity, memory, governance, provenance, and authority.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import math
import tempfile
import threading
import copy
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


MODULE_NAME = "SarahMemoryWorldMatrixFabric"
MODULE_VERSION = "0.1.0-draft"
WORLD_SCHEMA = "SARAHMEMORY_WORLD_MATRIX_STATE_V1"
WORLD_EVENT_SCHEMA = "SARAHMEMORY_WORLD_EVENT_V1"
WORLD_PACKET_SCHEMA = "SMWORLD_PACKET_V1"
AVATAR_PANEL_WORLD_PACKET_SCHEMA = "SARAHMEMORY_AVATAR_PANEL_WORLD_PACKET_V1"
HUD_PACKET_SCHEMA = "SMHUD_PACKET_V1"


# Explicit chat target: read-only, browser-reported simulation evidence.
# No tool dispatch, persisted memory, source text or provider calls.
def world_knowledge_evidence(question: str, *, world_context: bool = False) -> Optional[Dict[str, Any]]:
    """Answer bounded design questions from the existing World profile, not live state.

    The question is only a selector. No client-supplied facts, execution, I/O,
    memory mutation or provider calls are accepted by this interface.
    """
    import re
    raw = str(question or "").strip().lower().replace("’", "").replace("'", "")
    if not raw or len(raw) > 220 or re.search(r"[\n;\x00]", raw):
        return None
    q = re.sub(r"[^a-z0-9 ]", " ", raw)
    q = " ".join(q.split())
    m = re.fullmatch(r"(?:what (?:is|are) |whats |tell me about |describe |explain |how advanced is |who (?:built|created|designed) )(?:the |that )?(.+)", q)
    if not m:
        return None
    subject = m.group(1)
    anchored = bool(re.search(r"\bsarahmemory world(?: matrix)?\b", subject))
    subject = re.sub(r"\s+(?:in|of|within) (?:the )?sarahmemory world(?: matrix)?$", "", subject)
    aliases = {
        "sarahmemory world": "overview", "sarahmemory world matrix": "overview",
        "world matrix": "overview", "world": "overview",
        "zones": "geography", "geography": "geography", "world zones": "geography", "dinosaur": "maintenance_leviathan",
        "maintenance leviathan": "maintenance_leviathan", "leviathan": "maintenance_leviathan",
        "volcano": "volcano", "volcano portal": "volcano", "mechanical dragon": "dragon",
        "dragon": "dragon", "buildings": "buildings", "facilities": "buildings",
        "spacecraft": "pathfinder", "ship": "pathfinder", "pathfinder": "pathfinder",
        "hack the planet": "hacktheplanet", "cryptology lab": "hacktheplanet",
        "matrix theme": "matrix", "citizens": "citizens",
        "world comparison profile": "comparison_profile",
    }
    zone = next((z for z in world_geography_profile()["zones"] if subject in {z["name"].lower(), "zone " + str(z["id"]), z["key"].replace("_", " ")}), None) if world_context or anchored else None
    topic = "zone" if zone else aliases.get(subject)
    if not topic or not (world_context or anchored or subject in {"maintenance leviathan", "sarahmemory world", "sarahmemory world matrix"}):
        return None
    if q.startswith(("who built ", "who created ", "who designed ")):
        if topic != "overview":
            return None
        # Creator of the platform is supplied by CognitiveSelf, not inferred
        # from a simulation citizen, asset name or model output.
        return {"topic": "creator", "source": "SarahMemoryWorld.design_profile", "reply": "", "execution_authority": False}
    profile = world_development_profile()
    integration = profile["theme_world_integration"]
    if topic == "overview":
        facts = {"schema": profile["schema"], "population_target": profile["population_target"],
                 "population_status": profile["population_status"], "active_ceiling": profile["autonomy"]["active_population_ceiling"],
                 "themes": [r["theme"] for r in profile["autonomy"]["theme_transfer"]]}
        reply = ("SarahMemory World Matrix is the local simulated civilization and research environment described by " + facts["schema"] + ". "
                 + f"The design specifies an initial objective of {facts['population_target']} embodiments (not instantiated, not a permanent cap); no fixed citizen ceiling is configured. "
                 + "Its theme-learning domains include " + ", ".join(facts["themes"]) + ".")
    elif topic == "comparison_profile":
        autonomy = profile["autonomy"]
        facts = {
            "population_target": profile["population_target"],
            "population_status": profile["population_status"],
            "embodiment_classes": [r["classification"] for r in profile["embodiments"]],
            "citizen_agent_semantics": autonomy["population_semantics"],
            "decision_method": autonomy["decision_method"],
            "goals": [r["description"] for r in autonomy["goal_catalog"]],
            "learning_boundary": dict(autonomy["learning_boundary"]),
            "execution_authority": profile["execution_authority"],
            "physical_action_authority": profile["physical_action_authority"],
        }
        if (facts["citizen_agent_semantics"] != "one_existing_citizen_one_agent"
                or facts["decision_method"] != "bounded_seeded_utility_with_outcome_feedback"
                or facts["learning_boundary"].get("virtual_memory_only") is not True
                or facts["learning_boundary"].get("core_promotion") != "existing_explicit_consent_and_governed_verification_only"
                or facts["execution_authority"] is not False or facts["physical_action_authority"] is not False):
            # Do not present a stale prose interpretation of a changed contract.
            return None
        reply = ("SarahMemory World Matrix is a local simulated civilization and research environment. "
                 + "Its configured digital embodiment classes are " + ", ".join(facts["embodiment_classes"]) + ". "
                 + "Each existing simulated citizen represents one agent under the configured population semantics; target population is not a live census. "
                 + "Citizen decisions use bounded utility with outcome feedback; configured goals include "
                 + "; ".join(facts["goals"]) + ". "
                 + "The learning boundary is virtual memory; promotion to CORE requires existing explicit consent and governed verification. "
                 + "The World design grants no execution or physical action authority.")
    elif topic == "geography":
        facts = profile["geography"]
        reply = "The local World uses 49 contiguous synthetic regions: " + "; ".join(f"{z['id']} {z['name']}" for z in facts["zones"]) + ". Zone 5 retains the original landmass. The initial population objective is 100, not a permanent population cap."
    elif topic == "zone":
        facts = dict(zone)
        reply = (f"Zone {zone['id']} is {zone['name']}, a {zone['biome']} region. Configured resource opportunities: " + ", ".join(zone["resources"]) + ". Simulated discovery opportunities: " + ", ".join(zone["discoveries"]) + ". These are design opportunities, not observed or verified resource inventories.")
    elif topic in {"volcano", "dragon"}:
        facts = dict(integration["volcano"])
        reply = ("The World volcano and mechanical dragon belong to the virtual citizen containment simulation. "
                 + f"The configured transfer destination is {facts['destination'].upper()}; AgentX first opportunity is {'enabled' if facts['agentx_first_chance'] else 'disabled'}. "
                 + f"The configured dragon miss probability is {facts['dragon_miss_probability']:.0%}, with misses routed to the {facts['miss_destination'].replace('_', ' ')}. "
                 + "Random virtual drills require session opt-in. There is no real-agent enforcement authority.")
    elif topic == "maintenance_leviathan":
        facts = dict(integration[topic])
        reply = ("The dinosaur is the Maintenance Leviathan, representing simulated diagnostic observation and maintenance. "
                 + "Its associated organs are " + ", ".join(facts["organs"]) + ". "
                 + "Its virtual TRON transfer is limited to an explicitly selected nearby citizen. It cannot close production tickets or perform actual cleanup.")
    elif topic == "buildings":
        facts = {"sites": profile["regional_facilities"]["sites"], "styles": profile["construction"]["styles"]}
        reply = ("The configured regional facilities include " + ", ".join(row["id"].replace("_", " ") for row in facts["sites"]) + ". "
                 + "Procedural building styles include " + ", ".join(row["id"].replace("_", " ") for row in facts["styles"]) + ". "
                 + "These are design registries, not a count of currently rendered buildings.")
    elif topic == "citizens":
        facts = {"target": profile["population_target"], "status": profile["population_status"], "active_ceiling": profile["autonomy"]["active_population_ceiling"], "goals": profile["autonomy"]["goal_catalog"]}
        reply = (f"The World design describes a target of {facts['target']} embodiments, not an actual live population. Population is resource-dependent; no fixed citizen ceiling is configured. "
                 + "Configured goals include " + ", ".join(row["description"] for row in facts["goals"]) + ".")
    else:
        facts = dict(integration[topic])
        if topic == "pathfinder":
            reply = (f"Pathfinder represents local simulated flight and adaptive network-routing research. Voyager runs for {facts['space_seconds']} active seconds and World navigation for {facts['world_seconds']}. "
                     + "Associated organs: " + ", ".join(facts["network_organs"]) + ". It has no production network authority.")
        elif topic == "hacktheplanet":
            reply = (f"Hack the Planet has {facts['stations']} configured stations and {facts['algorithm_count']} exercise types, with queued or random assignments after verification. "
                     + "Its research site is the cryptology facility. Eligible retention requires explicit consent; these are closed synthetic lessons.")
        else:
            reply = "The Matrix theme represents " + facts["scope"].replace("_", " ") + ". Its emergence is a read-only glyph projection and eligible retention requires explicit consent."
    return {"topic": topic, "source": "SarahMemoryWorld.design_profile", "reply": reply + " (Configured World design; not a live observation.)",
            "facts": facts, "schema": profile["schema"], "execution_authority": False}


# Citizen names are generated by the existing worldSociety identity contract.
# This cross-language check mirrors its 32-bit arithmetic exactly; it does
# not allocate identities or infer a real identity from a name.
def _world_citizen_name(identity, generation):
    given = ("Alden","Mira","Cora","Ilan","Tessa","Rowan","Lina","Emmett","Nia","Soren","Leona","Kellan","Amara","Dorian","Elsa","Tarin")
    family = ("Reed","Vale","Stone","Aster","Brook","Hale","Wren","Field","Moss","Hart","Quill","Dale")
    h = (((identity+1)*2654435761) ^ ((generation+1)*2246822519)) & 0xffffffff
    return f"{given[h % len(given)]} {family[(h >> 8) % len(family)]} · {identity+1}/G{generation}"


def _world_citizen_selector(text):
    import re
    return " ".join(text.replace("“","").replace("”","").replace('"',"").replace("·"," ").lower().split())


def _world_citizen_request(text):
    import re
    if not isinstance(text,str) or len(text)>220 or re.search(r"[\r\n;\x00]",text):
        return None
    q = re.sub(r"^(?:sarah|agentx)[:, ]+", "", re.sub(r"[?!.]+$","",text.strip()).replace("’","'"),flags=re.I).strip()
    patterns = (
        ("self",r"(?:what is|what's) (.+?) (?:thinking|learning|working toward)(?: right now)?"),
        ("self",r"(?:what is|what's|show me) (.+?)(?:'s|s') (?:self-awareness|self awareness|self-model|self model|cognitive state|goals?)"),
        ("self",r"is (.+?) self[- ]aware"),
        ("activity",r"(?:what is|what's) (.+?) (?:doing(?: right now| currently)?|currently doing)"),
        ("location",r"where is (.+?)(?: right now| currently)?"),
        ("rank",r"(?:what is|what's) (.+?)(?:'s|s') (?:rank|level|xp)"),
        ("health",r"(?:how is|how's) (.+?)(?: doing| feeling)?"),
        ("health",r"(?:what is|what's) (.+?)(?:'s|s') (?:health|condition)"),
        ("occupation",r"(?:what is|what's) (.+?)(?:'s|s') (?:job|occupation|profession|career)"),
        ("profile",r"(?:tell me about|who is|show(?: me)?|inspect|profile of) (.+)"),
        ("profile",r"(?:what are|what is|what's) (.+?)(?:'s|s') (?:stats|profile)"),
    )
    for intent,pattern in patterns:
        match=re.fullmatch(pattern,q,re.I)
        if not match:
            continue
        value=match[1].strip()
        if re.fullmatch(r"(?:the )?(?:selected|this) (?:civilian|citizen)",value,re.I):
            return intent,"selected"
        value=re.sub(r"^(?:the )?(?:world )?(?:civilian|citizen)\s+","",value,flags=re.I)
        selector=_world_citizen_selector(value)
        if re.fullmatch(r"(?:c?[0-9]{1,10}(?:[ /]g[0-9]{1,10})?|[a-z]{2,16} [a-z]{2,16}(?: [0-9]{1,10}/g[0-9]{1,10})?)",selector):
            return intent,selector
    return None


def _world_citizen_ref(value):
    return (isinstance(value,dict) and type(value.get("id")) is int and 0<=value["id"]<10**9 and value["id"]!=48
            and type(value.get("generation")) is int and 0<=value["generation"]<=10**9
            and value.get("name")==_world_citizen_name(value["id"],value["generation"]))


def _world_citizen_matches(value, selector):
    import re
    if not _world_citizen_ref(value):
        return False
    if selector=="selected":
        return True  # browser selection is a report, not a server witness
    name=_world_citizen_selector(value["name"])
    if selector in (name,re.sub(r" [0-9]+/g[0-9]+$","",name)):
        return True
    match=re.fullmatch(r"c?([0-9]{1,10})(?:[ /]g([0-9]{1,10}))?",selector)
    return bool(match and int(match[1])==value["id"]+1 and (match[2] is None or int(match[2])==value["generation"]))


def _world_grid_zone(x, z):
    """The same 7 x 7 coordinate mapping as avatarEmbodiment.ts.
    A coordinate outside the registered terrain cannot be a scene observation.
    """
    if type(x) is not int or type(z) is not int or not (-282 <= x <= 305 and -190 <= z <= 369):
        return None
    # Zone centers are the canonical synthetic geography, not geographic coordinates.
    for region in world_geography_profile()["zones"]:
        cx, cz = region["cell"]["x"], region["cell"]["z"]
        if cx - 36 <= x <= cx + 47 and cz - 40 <= z <= cz + 39:
            return region["id"]
    return None


def _world_citizen_profile(value):
    import math
    import re
    if not _world_citizen_ref(value):
        return False
    p=value
    def integer(key,limit=10**9,minimum=0):
        return type(p.get(key)) is int and minimum<=p[key]<=limit
    if not (integer("faction",2) and integer("role",11) and integer("residence",49,1) and integer("age")
            and all(integer(k,100) for k in ("skill","health","hunger","illness","injury","education","motivation"))
            and all(integer(k) for k in ("xp","experience","quests","visits","contacts")) and integer("wallet",10000)
            and integer("rank",100,1) and p["rank"]==1+min(99,math.isqrt(p["xp"]//10))
            and type(p.get("council")) is bool and p.get("phase") in ("Childhood","Education","Retired","Recovering","Seeking work","Working")
            and all(isinstance(p.get(k),str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9 /-]{0,47}",p[k]) for k in ("profession","purpose"))):
        return False
    m=p.get("selfModel")
    if m is not None:
        bounds=lambda key,maximum,minimum=0:type(m.get(key)) is int and minimum<=m[key]<=maximum
        if (not isinstance(m,dict) or set(m)!={"observedTick","turns","goal","reviews","progress","outcome","wellbeing","stress","preferredGoal"}
                or not all(bounds(k,10**9) for k in ("observedTick","turns")) or not bounds("goal",8)
                or not bounds("reviews",m["turns"]) or not bounds("progress",m["reviews"]) or not bounds("outcome",1,-1)
                or not bounds("wellbeing",100) or not bounds("stress",100) or not (m.get("preferredGoal")==0 and type(m["preferredGoal"]) is int or bounds("preferredGoal",8,3))):
            return False
    s=p.get("scene")
    if s is None:
        return True
    return (isinstance(s,dict) and type(s.get("zone")) is int and 1<=s["zone"]<=49
            and _world_grid_zone(s.get("cellX"), s.get("cellZ")) == s["zone"]
            and s.get("kind") in ("work","social","market","travel","rest","research")
            and s.get("motion") in ("moving","traveling","waiting","stationary","paused")
            and all(type(s.get(k)) is int and abs(s[k])<=10000 for k in ("cellX","cellZ"))
            and ("destinationZone" not in s or type(s["destinationZone"]) is int and 1<=s["destinationZone"]<=49)
            and ("destinationSite" not in s or isinstance(s["destinationSite"],str) and re.fullmatch(r"[a-z0-9_-]{1,40}",s["destinationSite"])))


def _world_citizen_answer(question, observation, sites):
    request=_world_citizen_request(question)
    if request is None:
        return None
    intent,selector=request
    lookup=observation.get("citizenLookup")
    if not isinstance(lookup,dict) or lookup.get("status")=="unavailable":
        return False,"I do not have a fresh citizen directory or selected citizen. Open World, select a citizen or use their full name and ID, and ask again."
    status=lookup.get("status")
    if status=="not_found":
        return False,"The current browser-reported living roster has no matching citizen. Check the displayed name, citizen ID and generation; a departed identity is not a current actor."
    if status=="ambiguous":
        rows=lookup.get("candidates")
        count=lookup.get("matches")
        if selector=="selected" or type(count) is not int or not 2<=count<=observation["citizens"] or not isinstance(rows,list) or len(rows)!=min(4,count) or not all(_world_citizen_matches(r,selector) for r in rows) or len({(r["id"],r["generation"]) for r in rows})!=len(rows):
            return False,"The citizen lookup report is inconsistent. Please select the citizen again."
        return False,f"I found {count} reported matches. Please use a full generation-qualified identity: " + "; ".join(r["name"] for r in rows) + ("; additional matches exist." if count>len(rows) else ".")
    p=lookup.get("profile")
    if status!="found" or observation["citizens"]<1 or not _world_citizen_profile(p) or not _world_citizen_matches(p,selector):
        return False,"I cannot verify the structure or identity match of that local citizen report. Please select the citizen again."
    zones={z["id"]:z["name"] for z in world_geography_profile()["zones"]}
    roles=("Farming","Forestry","Construction","Research","Clinic","Craft workshop","Forge","Hunting","Gathering","Fishery","Civil defense","Market")
    name=p["name"]; residence=zones[p["residence"]]
    s=p.get("scene")
    activity=f"No live scene actor was observed for {name}; the simulation reports a {p['phase'].lower()} civilian with the {roles[p['role']]} assignment."
    if s is not None and observation["observed"]==0:
        return False,"No observed actors are available; the citizen scene report is inconsistent."
    if s is not None:
        goals={"work":"work goal","social":"social goal","market":"market goal","travel":"travel goal","rest":"rest goal","research":"research goal"}
        activity=f"{name} is reported {s['motion']} in {zones[s['zone']]} (grid {s['cellX']}, {s['cellZ']}), with a {goals[s['kind']]}."
        if s.get("destinationZone") is not None:
            activity+=f" The reported destination region is {zones[s['destinationZone']]}."
        if s.get("destinationSite") in sites:
            activity+=f" Registered destination: {sites[s['destinationSite']]}."
        if observation["worldPaused"]:
            activity=f"The World is paused. Last reported actor: {name} in {zones[s['zone']]} (grid {s['cellX']}, {s['cellZ']}), with a {goals[s['kind']]}."
    rank=f"Academy rank: level {p['rank']}, {p['xp']} XP, skill {p['skill']}/100. " + ("Current elected faction council office." if p["council"] else "No current elected faction council office reported.")
    health=f"Health {p['health']}%, hunger {p['hunger']}%, illness {p['illness']}%, injury {p['injury']}%; life phase {p['phase']}."
    occupation=f"Profession: {p['profession']}; current economic assignment: {roles[p['role']]}; career experience {p['experience']}; education {p['education']}%."
    m=p.get("selfModel")
    if m and m["observedTick"]>observation["tick"]:
        return False,"The reported self-model is ahead of the current simulation tick."
    self_report=""
    if m:
        labels=("not yet selected","food","health and recovery","education","family and relationships","recreation","community planning","research","knowledge study")
        prior={-1:"deterioration",0:"no measured change",1:"improvement"}[m["outcome"]]
        self_report=(f" Functional self-model at tick {m['observedTick']}: goal {labels[m['goal']]}; {m['turns']} cognitive turns, "
                     f"{m['reviews']} outcome reflections, {m['progress']} improvements. Last reflected outcome: {prior}. "
                     f"Simulated wellbeing {m['wellbeing']}%, stress {m['stress']}%; "
                     f"learned preference: {labels[m['preferredGoal']] if m['preferredGoal'] else 'not yet established'}. "
                     "These are bounded simulation state and affect indicators, not evidence of subjective consciousness.")
    if intent=="self":
        reply=(name+"."+self_report if m else f"{name} has a registered identity, but no current self-model observation is available yet.")
    elif intent=="activity":
        reply=activity+f" Profession: {p['profession']}; residence: {residence}."
    elif intent=="location":
        reply=activity+f" Registered simulated residence: {residence}."
    elif intent=="rank":
        reply=f"{name}. {rank}"
    elif intent=="health":
        reply=f"{name}. {health}"
    elif intent=="occupation":
        reply=f"{name}. {occupation}"
    else:
        reply=(f"{name} — faction {p['faction']+1}, simulated age {p['age']}, residence {residence}. {rank} {occupation} {health} "
               f"Local balance {p['wallet']} credits; motivation {p['motivation']}%; purpose {p['purpose']}. "
               f"Completed quests {p['quests']}, observed visits {p['visits']}, contacts {p['contacts']}. {activity}"+self_report)
    return True,reply


# R10: typed, question-scoped, read-only citizen evidence. No generated free-form
# text, commands, model authority, or new route. The current World bridge
# applies its existing SML ingress, Governor, Compare and Ledger gates.
_WORLD_CITIZEN_CONVERSATION_QUESTIONS = frozenset({
    "what are the citizens saying", "what are they saying to each other",
    "what are the citizens talking about", "show citizen chat",
    "show the citizen chat thread", "what have the citizens learned",
    "are the citizens self-aware", "are the citizens self aware", "how many citizens are self-aware", "how many citizens are self aware",
    "why did the population decrease", "why is the population decreasing",
    "how many weddings have occurred",
})


def _world_citizen_conversation_answer(q, observation):
    report = observation.get("citizenConversation")
    invalid = False, "No valid fresh R10 citizen conversation report is available. Open the World view and let the local simulation advance."
    n = lambda x, max_n=10**9: type(x) is int and 0 <= x <= max_n
    keys = ("tick", "population", "participants", "sequence", "studies", "marriages", "weddings", "leisure", "projects", "anchor", "births", "deaths")
    if not isinstance(report, dict) or any(not n(report.get(k)) for k in keys):
        return invalid
    if (report["tick"] != observation["tick"] or report["population"] != observation["citizens"]
            or report["participants"] > report["population"] or report["anchor"] > report["tick"]
            or report["weddings"] > report["marriages"] or type(report.get("residual")) is not int
            or abs(report["residual"]) > 10**9):
        return invalid
    rows = report.get("packets")
    if not isinstance(rows, list) or len(rows) > 8 or len(rows) > report["sequence"]:
        return invalid
    for i, row in enumerate(rows):
        if (not isinstance(row, dict) or any(not n(row.get(k)) for k in ("seq", "tick", "from", "fg", "to", "tg", "kind", "zone", "a", "b"))
                or row["seq"] != report["sequence"] - i or row["tick"] > report["tick"]
                or row["from"] >= 10**9 or row["to"] >= 10**9 or row["from"] == 48 or row["to"] == 48
                or row["from"] == row["to"] or not 1 <= row["zone"] <= 49 or row["kind"] > 13):
            return invalid
        kind, a, b = row["kind"], row["a"], row["b"]
        if ((kind == 0 and a not in (1, 2, 6)) or (kind == 1 and b > 100)
            or (kind == 2 and (a > 20 or b > 20)) or (kind == 3 and (a > 40 or b != 1))
            or (kind in (4, 5) and (a > 10 or b > 10)) or (kind == 7 and (a == 48 or a >= 10**9 or b != 2))
            or (kind == 8 and (a == 48 or a >= 10**9)) or (kind == 9 and (a >= 32 or b != 1))
            or (kind >= 10 and (row["zone"] not in (37,38,40,44,46) or a > (34 if kind==12 else 12) or b > 12))):
            return invalid
        if kind in (10,11):
            author = row["from"] if kind == 10 else row["to"]
            baseline = 6 if row["zone"] == 37 else 7 if row["zone"] == 44 else 5
            demands = [(row["tick"] + author + row["zone"] + j * 7) % 12 + 1 for j in range(12)]
            fixed = sum(d <= baseline <= d + 2 for d in demands)
            adaptive = sum(d <= d + (3 if (row["tick"]+row["zone"]+j)%5==0 else -1 if j%7==0 else 0) <= d + 2 for j, d in enumerate(demands))
            if (a,b) != (fixed,adaptive):
                return invalid
            if kind == 11 and i + 1 < len(rows):
                prior = rows[i + 1]
                if (prior["kind"] != 10 or prior["tick"] != row["tick"] or prior["zone"] != row["zone"]
                        or prior["from"] != row["to"] or prior["to"] != row["from"]
                        or prior["fg"] != row["tg"] or prior["tg"] != row["fg"]):
                    return invalid
        if kind in (12,13):
            author = row["from"] if kind==12 else row["to"]
            zone,tick = row["zone"],row["tick"]
            def evaluate(policy, held=False):
                gain=(0,50,75,100,125)[policy//7]
                bias=policy%7-2
                score=baseline=0
                for j in range(12):
                    seed=(tick%997+(author%997)*17+zone*31+j*53+(509 if held else 0))%997
                    demand=1+seed%(16 if held else 12)
                    observed=max(0,demand+seed%5-2)
                    applied=max(0,(observed*gain+50)//100+bias)
                    fixed=6 if zone==37 else 7 if zone==44 else 5
                    score+=int(demand<=applied<=demand+2)
                    baseline+=int(demand<=fixed<=demand+2)
                return score,baseline
            policy=max(range(35),key=lambda p:evaluate(p)[0])
            train=evaluate(policy)[0]
            held,baseline=evaluate(policy,True)
            if (a,b)!=((policy,train) if kind==12 else (baseline,held)):
                return invalid
            if kind==13 and i+1<len(rows):
                prior=rows[i+1]
                if (prior["kind"]!=12 or prior["tick"]!=row["tick"] or prior["zone"]!=zone
                        or prior["from"]!=row["to"] or prior["to"]!=row["from"]
                        or prior["fg"]!=row["tg"] or prior["tg"]!=row["fg"]):
                    return invalid
    # SAME: independently reconcile paired arithmetic reports using exact integer
    # arithmetic. A lone answer at the bounded history boundary is not verified.
    for i, row in enumerate(rows):
        if row["kind"] == 3 and i + 1 < len(rows):
            prior = rows[i + 1]
            if (prior["kind"] != 2 or prior["tick"] != row["tick"] or prior["from"] != row["to"]
                    or prior["to"] != row["from"] or prior["fg"] != row["tg"] or prior["tg"] != row["fg"]
                    or sum((prior["a"], prior["b"])) != row["a"]):
                return invalid
    if q in ("why did the population decrease", "why is the population decreasing"):
        death = observation.get("civilization")
        lifetime = death.get("deaths") if isinstance(death, dict) else None
        delta = report["births"] - report["deaths"]
        return True, (f"Since R10 adopted the checkpoint at tick {report['anchor']}, the local ledger reports "
                      f"{report['births']} births and {report['deaths']} deaths (net {delta:+d}), with {report['population']} living citizens. "
                      f"Census accounting residual: {report['residual']}. "
                      + (f"The lifetime death ledger contains {lifetime} events. " if n(lifetime) else "")
                      + "Rendering does not remove citizens. Earlier changes need their historical checkpoints; these totals do not prove a cause.")
    if q == "how many weddings have occurred":
        return True, f"The R10 ledger reports {report['marriages']} new household partnerships and {report['weddings']} simulated wedding ceremonies."
    if q in ("are the citizens self-aware","are the citizens self aware","how many citizens are self-aware","how many citizens are self aware"):
        if not n(report.get("selfModels"),report["population"]) or not n(report.get("reflections")):
            return False,"No compatible current self-model census has been reported."
        return True,(f"{report['selfModels']} of {report['population']} living citizens have a functional self-model; "
                     f"{report['participants']} have taken cognitive turns and the living roster retains {report['reflections']} outcome reflections. "
                     "Their simulated needs, preferences and goals influence local decisions. This is functional individual cognition, not evidence of subjective consciousness or external authority.")
    if q == "what have the citizens learned":
        return True, (f"{report['participants']} of {report['population']} living citizens have taken a cognitive turn. "
                      f"The local ledger reports {report['studies']} arithmetic exercises, {report['projects']} district sketches and "
                      f"{report['leisure']} venue activities. These are bounded simulated activities, not a trained external AI model.")
    if not rows:
        return True, "No recent citizen messages have been recorded yet."
    lines = []
    for row in reversed(rows[:4]):
        kind, a, b = row["kind"], row["a"], row["b"]
        if kind == 0:
            sentence = {1: "I need food; what supplies are available?", 2: "I need care; how is our district service?", 6: "How are our district resources doing?"}[a]
        elif kind == 1:
            sentence = f"The district reports {a} food units and service level {b}/100."
        elif kind == 2:
            sentence = f"Let's practice arithmetic: {a} + {b}?"
        elif kind == 3:
            sentence = f"The reported answer is {a}."
        elif kind == 4:
            sentence = f"Let's build our relationship. Familiarity is {a}/10 and {b}/10."
        elif kind == 5:
            sentence = "We both agreed to form a household partnership."
        elif kind == 6:
            sentence = f"I recorded a district sketch: {a} residents, {b} food units."
        elif kind == 7:
            sentence = f"We registered our simulated wedding with citizen C{a+1} as witness and paid {b} credits."
        elif kind == 8:
            sentence = f"Our household welcomed citizen C{a+1}, generation {b}."
        elif kind == 10:
            sentence = f"I tested a normalized regional resource/handling model: baseline {a}/12 vs adaptive {b}/12; requesting independent replay."
        elif kind == 11:
            sentence = f"Peer replay: baseline {a}/12 vs adaptive {b}/12. Candidate {'merits review' if b > a else 'has no established improvement'}; no policy automatically adopted."
        elif kind == 12:
            sentence = f"I searched 35 normalized policies; candidate #{a+1} scored {b}/12 on training."
        elif kind == 13:
            sentence = f"Held-out test: baseline {a}/12, candidate {b}/12. No automatic policy adoption."
        else:
            sentence = f"I attended a district leisure venue and paid {b} credit."
        lines.append(f"C{row['from']+1}/G{row['fg']} → C{row['to']+1}/G{row['tg']}: {sentence}")
    return True, (f"The local simulation reports {report['sequence']} messages. Here are the latest recorded exchanges: "
                  + " | ".join(lines) + " These are decoded simulation packets, not independently generated human conversations.")


def _world_environment_question(text):
    import re
    if not isinstance(text,str) or len(text)>120 or re.search(r"[\r\n;\x00]",text):
        return False
    return text.strip().lower().rstrip("?!.") in _WORLD_CITIZEN_CONVERSATION_QUESTIONS or text.strip().lower().rstrip("?!.") in {
        "describe the selected environment","what problems are in the world",
        "what is the traffic situation","where is the dinosaur",
        "what did the field inquiry find","what did the traffic trial find","what did the sobje scan find"}


def _world_environment_answer(q, observation):
    """Reason over question-scoped synthetic observations, never promote them as facts."""
    import math
    import re
    names = {z["id"]: z["name"] for z in world_geography_profile()["zones"]}
    if not _world_environment_question(q):
        return None
    if q in _WORLD_CITIZEN_CONVERSATION_QUESTIONS:
        return _world_citizen_conversation_answer(q, observation)
    if q=="what did the sobje scan find":
        receipt=observation.get("visionReceipt")
        if not isinstance(receipt,str) or not re.fullmatch(r"rcpt_[a-f0-9]{32}",receipt):
            return False,"No recent SOBJE scan receipt is available. Request a new scan in World Vision."
        try:
            from SarahMemoryLedger import get_governance_receipts
            for row in get_governance_receipts(domain="world_vision",event_type="WORLD_VIRTUAL_FRAME_OBSERVATION",limit=16):
                m=row.get("metadata",{})
                if row.get("receipt_id")==receipt and row.get("verdict")=="SIMULATED" and 0<=time.time()-row["ts"]<=60 and m.get("source")=="synthetic_browser_frame" and m.get("learning_allowed") is False and type(m.get("target_count")) is int and 0<=m["target_count"]<=8 and m.get("method") in ("pixel_regions","model"):
                    method="unclassified pixel regions" if m["method"]=="pixel_regions" else "model classifications"
                    classes=m.get("visual_classes")
                    details=""
                    if isinstance(classes,list) and len(classes)<=m["target_count"] and all(isinstance(x,str) and re.fullmatch(r"[A-Za-z0-9 ()/-]{1,100}",x) for x in classes):
                        if classes:details=" Reported "+("class/color detections: " if m["method"]=="model" else "region colors: ")+", ".join(classes)+"."
                    return True,f"My SOBJE scan recorded {m['target_count']} {method} in a synthetic frame."+details+" This does not authenticate a civilian or establish real-world facts. Cross-check the clicked terrain or citizen record for world metadata."
        except Exception:
            pass
        return False,"No recent matching synthetic SOBJE Ledger receipt was found."
    e = observation.get("environmentEvidence")
    integer = lambda x, limit=10**9: type(x) is int and 0 <= x <= limit
    def fields(v, keys):
        return isinstance(v, dict) and all(integer(v.get(k)) for k in keys)
    def zones(v):
        return isinstance(v, list) and len(v) <= 49 and all(integer(x,49) and x > 0 for x in v) and len(set(v)) == len(v)
    invalid = (False, "No valid fresh environment observation is available.")
    if not fields(e, ("zone","food","goods","residents","shortages","crimes","cases","service","tax")) or e["zone"] not in names or e.get("scope") not in ("selected","avatar") or e["service"] > 100 or e["tax"] > 100 or e["residents"] > observation["citizens"]:
        return invalid
    t,p=e.get("traffic"),e.get("patrol")
    if not fields(t,("drivers","moving","waiting","longWait","cellTransitions","pedestrianStops","reroutes")) or t["drivers"] > 32 or t["moving"]+t["waiting"] != t["drivers"] or t["longWait"] > t["waiting"] or not zones(t.get("routeZones")) or not zones(t.get("observedZones")):
        return invalid
    if not fields(p,("zone","target","failed","rounds")) or p["zone"] not in names or p["target"] not in (0,*names) or not zones(p.get("visited")) or p.get("phase") not in ("walking","waiting","transfer"):
        return invalid
    district=names[e["zone"]]
    if q=="where is the dinosaur":
        return True, f"The Maintenance Leviathan is reported in {names[p['zone']]}, {p['phase']}, heading to {names.get(p['target'],'the next patrol assignment')}. It has reached {len(p['visited'])} zones in the current tracked circuit, completed {p['rounds']} full circuits and encountered {p['failed']} unavailable route attempts. It cannot walk across open water."
    if q=="what is the traffic situation":
        recommendation = "Investigate prolonged waits and compare a different signal policy through the Travel or VR controls." if t["longWait"] else "Keep observing; current stops alone do not establish gridlock."
        return True, f"I observe {t['moving']} moving and {t['waiting']} waiting road drivers; {t['longWait']} have waited at least five seconds. There have been {t['cellTransitions']} traversed cells, {t['pedestrianStops']} pedestrian yields and {t['reroutes']} accepted detours. Movement has been observed in {len(t['observedZones'])} zones. {recommendation} Pedestrian safety takes priority."
    if q=="what did the field inquiry find":
        f=e.get("field")
        if not fields(f,("zone","tick")) or f["zone"] not in names or f["tick"] > observation["tick"] or f.get("kind") not in ("interview","investigation") or f.get("status") not in ("traveling","completed","failed","cancelled"):
            return False,"No valid field inquiry report is available."
        if f["status"]!="completed":
            return True,f"The {f['kind']} in {names[f['zone']]} is {f['status']}; no completed observation is claimed."
        if f["kind"]=="interview":
            if not fields(f,("id","generation","health","hunger","motivation")) or f["id"]>10**9-1 or any(f[k]>100 for k in ("health","hunger","motivation")):
                return invalid
            name=_world_citizen_name(f["id"],f["generation"])
            details=""
            if all(isinstance(f.get(k),str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9 /-]{0,47}",f[k]) for k in ("profession","purpose")):
                details=f" The modeled response describes their career as {f['profession']} and purpose as {f['purpose']}."
            return True,f"I reached and met simulated civilian {name}, C{f['id']+1}, generation {f['generation']}, in {names[f['zone']]}. At contact the profile reported health {f['health']}%, hunger {f['hunger']}%, motivation {f['motivation']}%."+details+" This is a state-derived simulated exchange, not an independently reasoning interview."
        if not fields(f,("foodBefore","shortagesBefore","food","shortages")):
            return invalid
        return True,f"I reached {names[f['zone']]} and sampled its district ledger. Food was {f['foodBefore']} at dispatch and {f['food']} on arrival. Cumulative unmet rations were {f['shortagesBefore']} and {f['shortages']}. These observations do not establish causation."
    if q=="what did the traffic trial find":
        r=e.get("trial")
        if not fields(r,("policy","startSecond","startTransitions","startWaiting")) or r["policy"]>2 or r.get("status") not in ("running","completed","cancelled"):
            return False,"No valid traffic trial is available."
        if r["status"]!="completed":return True,f"The user-selected traffic trial is {r['status']}; no result yet."
        prior=r.get("baselineRate")
        if not fields(r,("endSecond","endTransitions","endWaiting")) or r["endSecond"]-r["startSecond"]<20 or r["endTransitions"]<r["startTransitions"] or type(prior) not in (int,float) or not math.isfinite(prior) or not 0<=prior<=10**9:
            return invalid
        rate=(r["endTransitions"]-r["startTransitions"])/(r["endSecond"]-r["startSecond"])
        return True,f"Policy {('round robin','longest wait','weighted queue')[r['policy']]} yielded {rate:.2f} cell transitions per active second during the trial; earlier session-average rate {prior:.2f}. Waiting drivers changed from {r['startWaiting']} to {r['endWaiting']}. This is observational, not a controlled causal comparison."
    reply=f"My {e['scope']} region is {district}: {e['residents']} residents, {e['food']} food, {e['goods']} goods, {e['tax']}% tax, and {e['service']}% modeled service capacity."
    reply+=f" Historical unmet rations {e['shortages']}; theft events {e['crimes']}; cases {e['cases']}. "
    if e["residents"] and not e["food"]:reply+="Zero reported district food warrants a field investigation of the market and supply route. "
    elif e["shortages"]:reply+="Review supply and distribution; cumulative shortages alone do not prove current famine. "
    if t["longWait"]:reply+=f"{t['longWait']} road drivers show prolonged waits; investigate traffic using an explicitly selected policy trial. "
    if e["service"]<40 and e["residents"]:reply+="Check available clinic and public service capacity. "
    if e["crimes"]:reply+="Review local incident records without attributing guilt to any individual. "
    return True,reply+"I can travel to investigate the selected district or meet a selected visible civilian when you request it through World controls."


def world_avatar_chat_observation(text: str, observation: Any) -> Dict[str, Any]:
    import math
    import re
    def result(reply, ok=False, tick=None):
        return {"ok": ok, "reply": reply, "tick": tick, "source": "browser_simulation_report",
                "execution_authority": False, "physical_action_authority": False}
    if not isinstance(observation, dict):
        return result("My World scene is not providing a fresh observation. Open SarahMemory World and try again.")
    # Timestamp is a client claim, not a trusted clock witness. A stale or future
    # report is unusable; the browser also enforces a monotonic five-second TTL.
    stamp = observation.get("capturedAtMs")
    now = time.time() * 1000
    if type(stamp) not in (int, float) or not math.isfinite(stamp) or not -1000 <= now - stamp <= 5000:
        return result("My World observation has expired or has an invalid timestamp. Please try again.")
    required = ("tick", "activeSeconds", "citizens", "observed", "moving", "traveling", "waiting", "meetings")
    if any(type(observation.get(k)) is not int or not 0 <= observation[k] <= 10**9 for k in required):
        return result("My World observation is invalid.")
    if observation["observed"] > observation["citizens"] or any(observation[k] > observation["observed"] for k in ("moving", "traveling", "waiting")) or any(type(observation.get(k)) is not bool for k in ("worldPaused", "avatarPaused")):
        return result("My World observation is inconsistent.")
    position = observation.get("avatarPosition")
    if not isinstance(position, dict) or any(type(position.get(k)) not in (int, float) or not math.isfinite(position[k]) or abs(position[k]) > 100000 for k in ("x", "y", "z")):
        position = None
    if position is not None and observation.get("avatarZone") is not None:
        # Match JS worldToGrid (Math.round, including negative coordinates).
        x = math.floor(position["x"] / 1.2 + 11.5 + 0.5)
        z = math.floor(position["z"] / 1.2 + 9.5 + 0.5)
        if type(observation["avatarZone"]) is not int or _world_grid_zone(x, z) != observation["avatarZone"]:
            return result("The reported avatar position and registered zone are inconsistent. Please retry.")
    # Fixed vocabulary from the existing REGION_SITES registry, never user text.
    sites = {"home": "SarahMemory Central", "west": "Cedarbrook", "east": "Riverhaven",
             "market": "Central market", "clinic": "Central clinic", "forest": "Cedar forest",
             "lake": "Willow lake shore", "mountain": "Highland lookout", "farm": "South fields",
             "research": "Research station", "timberworks": "Cedar Timberworks", "fishery": "Willow Fishery",
             "depot": "South Agricultural Depot", "industry": "Riverhaven Industrial Yard",
             "civic": "East Civic and Medical Center", "observatory": "North Observatory",
             "cryptology": "Hack the Planet Research Lab", "volcano": "Volcano Portal Lookout"}
    sites.update({"zone-" + z["key"]: z["name"] for z in world_geography_profile()["zones"] if z["id"] != 5})
    sites.update({"regional-airport": "Regional airport & spaceport", "maritime-port": "Maritime cargo terminal"})
    site = observation.get("destinationSite")
    destination = sites.get(site) if isinstance(site, str) else None
    activity = observation.get("avatarActivity")
    if observation["worldPaused"] or observation["avatarPaused"]:
        activity = "paused"
    if activity not in ("paused", "walking", "flying", "mounted", "observing"):
        activity = None
    weather = observation.get("weather")
    if weather not in ("clear", "cloudy", "rain", "storm", "snow"):
        weather = "not observed"
    q = re.sub(r"[^a-z0-9 ]", "", str(text).lower()).strip()
    q = re.sub(r"^(sarah|agentx) +", "", q)
    # Question-scoped citizen records only. No full roster, command or provider
    # calls; a name collision is reported rather than selecting a random citizen.
    q=" ".join(q.split()).replace("selfaware","self aware")
    environmental = _world_environment_answer(q, observation) if _world_environment_question(text) else None
    if environmental is not None:
        packet = result(environmental[1]+f" (Browser-reported simulation, tick {observation['tick']}; not independently authenticated.)", environmental[0], observation["tick"])
        packet["environmental"] = True
        return packet
    citizen_reply = _world_citizen_answer(text, observation, sites)
    if citizen_reply is not None:
        return result(citizen_reply[1] + f" (Browser-reported simulation, tick {observation['tick']}; not independently authenticated.)", citizen_reply[0], observation["tick"])
    zone_id=observation.get("avatarZone")
    zone=next((z["name"] for z in world_geography_profile()["zones"] if type(zone_id) is int and z["id"]==zone_id),None)
    near_id=observation.get("nearbySite")
    near=sites.get(near_id) if isinstance(near_id,str) else None
    view=observation.get("cameraMode")
    q=" ".join(q.split())
    # Bounded conversational selectors, not unrestricted action routing.
    if q in {"what do you see", "what can you see", "describe what you see", "what is in front of you", "describe your view", "what are you looking at", "what does your world look like"}:
        reply = ("My first-person virtual camera is active. " if view=="first_person" else "My reported camera is in overview mode. " if view=="orbit" else "Camera mode is not reported. ")
        reply += (f"I am in {zone}. " if zone else "") + (f"The nearest registered site is {near}. " if near else "")
        reply += f"The simulated weather is {weather}. {observation['observed']} of {observation['citizens']} living citizens have scene observations. I am describing scene telemetry, not image recognition or physical vision."
    elif q in {"hello","hi","hey","good morning","good evening","good afternoon","how are you","how are you doing"}:
        reply=f"Hello. My World is {'paused' if observation['worldPaused'] else 'active'}, with {observation['citizens']} living citizens."
        if zone: reply+=f" I am currently in {zone}."
        reply+=" You can ask me about a citizen by name or ID, my activity, or the civilization."
    elif q in {"what can you do", "what can i ask you", "help", "how can you help", "what can you tell me"}:
        reply="I can describe my virtual location, activity, destination, camera view, weather, population, resources and civilization. Ask 'What is civilian C1 doing?' or 'Tell me about the selected citizen' for individual observations. I cannot take real-world actions through this read-only conversation."
    elif q in {"where are you", "where are you right now", "where are you in your world", "what is your location", "whats your location", "location"}:
        reply = (f"I am at virtual scene coordinates X {position['x']:.2f}, Y {position['y']:.2f}, Z {position['z']:.2f}." if position else "My virtual scene coordinates are not available.")
        if zone: reply += f" My reported region is {zone}."
        if near: reply += f" Nearest registered site: {near}."
    elif q in {"where are you going", "what is your destination", "whats your destination", "destination", "where are you headed"}:
        reply = f"My reported destination is {destination}." if destination else "No named destination is reported by my World scene."
    elif q in {"what are you doing", "what are you currently doing", "what is your activity", "activity"} and activity:
        descriptions = {"paused": "paused", "walking": "walking", "flying": "flying on the dragon", "mounted": "mounted on the dragon", "observing": "observing the scene without a reported movement task"}
        reply = f"My reported virtual activity is {descriptions[activity]}."
        if destination:
            reply += f" My reported destination is {destination}."
    elif q in {"how many citizens", "how many citizens are there", "population"}:
        reply = f"There are {observation['citizens']} simulated citizens, with {observation['observed']} observed actors."
    elif q in {"resources", "world resources", "civilization", "ecosystem", "resource shortages", "civilization status"}:
        eco = observation.get("ecosystem")
        keys = ("zones", "food", "wood", "ore", "births", "construction", "pressure", "experiments")
        if not isinstance(eco, dict) or any(type(eco.get(k)) is not int or not 0 <= eco[k] <= 10**9 for k in keys) or eco["zones"] != len(world_geography_profile()["zones"]) or eco["pressure"] > 7 or eco["experiments"] > 128:
            return result("No valid fresh resource ledger observation is available.", tick=observation["tick"])
        pressure = ", ".join(name for bit, name in ((1, "food"), (2, "water"), (4, "power")) if eco["pressure"] & bit) or "none reported"
        reply = (f"The browser reports {observation['citizens']} citizens across {eco['zones']} zones, reserves of {eco['food']} food, {eco['wood']} timber and {eco['ore']} ore in normalized simulation units; "
                 f"{eco['births']} resource-qualified births, {eco['construction']} construction projects and {eco['experiments']} recent utility trials. Shortage pressure: {pressure}.")
    elif q in {"civilian lifecycles", "regional economy", "world economy", "world population history", "world crime", "world transportation", "world settlements"}:
        life = observation.get("civilization")
        keys = ("deaths", "crimes", "residentialZones", "regionalHomes", "businesses", "transportRoutes", "shortages")
        if not isinstance(life, dict) or any(type(life.get(k)) is not int or not 0 <= life[k] <= 10**9 for k in keys) or life["residentialZones"] > min(49, observation["citizens"]):
            return result("No valid fresh civilian lifecycle observation is available.", tick=observation["tick"])
        reply = (f"The browser reports {observation['citizens']} living simulated citizens, {life['deaths']} historical deaths, "
                 f"{life['crimes']} recorded theft events, {life['residentialZones']} inhabited zones, "
                 f"{life['regionalHomes']} new regional homes, {life['businesses']} operating businesses, "
                 f"{life['transportRoutes']} normalized transport services and {life['shortages']} cumulative unmet food rations.")
    elif q in {"how many meetings", "how many meetings have occurred", "meetings"}:
        reply = f"The scene reports {observation['meetings']} local meetings in this observation session."
    elif q in {"what time is it", "what time is it in the world", "what time is it in your world", "world time", "world clock", "what day is it in the world"}:
        tick = observation["tick"]
        minute = (tick % 300) * 1440 // 300
        reply = f"It is World day {tick // 300 + 1}, {minute // 60:02d}:{minute % 60:02d}. A World day takes 5 minutes at the normal active tick rate; the home clock uses actual local time."
    elif q in {"what is the weather", "what is the weather like", "whats the weather", "weather"}:
        if position is not None and zone is not None:
            modeled = evaluate_world_zone_weather(tick=observation["tick"], zone=zone_id)
            season = ("spring","summer","autumn","winter")[modeled["season"]]
            reply = f"In {zone}, the deterministic world climate reports {modeled['condition']}, {modeled['temperature']}°C, modeled wind {modeled['wind']} km/h, during {season}. This is synthetic weather, not a real forecast."
        else:
            reply = f"The simulated weather is {weather}; a consistent avatar position is unavailable."
    elif q in {"what are you doing", "what are you currently doing", "what is happening", "whats happening", "how is the world doing", "how is your world", "what is happening in the world", "world status", "status", "how many citizens", "how many citizens are there", "hello", "hi", "how are you"}:
        state = "paused" if observation['worldPaused'] else "active"
        motion = "paused" if observation['avatarPaused'] or observation['worldPaused'] else "permitted (not proof of movement)"
        reply = (f"My World scene is {state}. AgentX motion is {motion}. "
                 f"There are {observation['citizens']} simulated citizens, {observation['observed']} observed actors, "
                 f"{observation['moving']} moving, {observation['traveling']} traveling and {observation['waiting']} waiting.")
    else:
        return result("I can currently report my World location, activity, destination, weather, population, resource observations, regional economy, civilian lifecycles, meetings, named civilian profiles and first-person camera context. Ask me what a civilian is doing, where they live, their rank, or their health. Other questions belong in GCAIOS Chat; World actions and unrestricted Avatar dialogue are not enabled by this observation interface.", tick=observation['tick'])
    return result(reply + f" (Browser-reported simulation, tick {observation['tick']}; not verified physical or CORE activity.)", True, observation['tick'])


# The actual installation's Python source registry is separate from simulated
# citizen identities. Inspect one bounded source file at a time, without importing it.
from functools import lru_cache as _world_lru_cache

@_world_lru_cache(maxsize=24)
def _world_source_symbols(path: str, mtime_ns: int, size: int):
    import ast
    import tokenize
    with tokenize.open(path) as stream:
        source = stream.read(2_000_001)
    if len(source) > 2_000_000:
        raise ValueError("source_limit")
    tree = ast.parse(source)
    rows = []
    class Visitor(ast.NodeVisitor):
        def __init__(self):
            self.scope = []
        def visit_ClassDef(self, node):
            self.record(node, "class")
        def visit_FunctionDef(self, node):
            self.record(node, "function")
        def visit_AsyncFunctionDef(self, node):
            self.record(node, "async_function")
        def record(self, node, kind):
            qualified = ".".join(self.scope + [node.name])
            args = [] if kind == "class" else [a.arg for a in node.args.posonlyargs + node.args.args + node.args.kwonlyargs]
            if kind != "class":
                args += [a.arg for a in (node.args.vararg, node.args.kwarg) if a is not None]
            rows.append({"symbol": qualified, "kind": kind, "line": node.lineno, "inputs": args[:100]})
            self.scope.append(node.name)
            self.generic_visit(node)
            self.scope.pop()
    Visitor().visit(tree)
    return tuple(rows)


def world_source_registry(api_root: Path, module_id: str = "", offset: int = 0) -> Dict[str, Any]:
    """Local source definitions only; never imports, invokes or exposes source bodies."""
    import sys
    core_root = Path(__file__).resolve().parent
    roots = (("core", core_root), ("api", Path(api_root).resolve()))
    modules = {}
    for group, root in roots:
        for path in sorted(root.glob("*.py"))[:160]:
            if path.is_symlink() or not path.is_file() or path.parent.resolve() != root:
                continue
            if group == "core" and not (path.name.startswith("Sarah") or path.name == "UnifiedAvatarController.py"):
                continue
            if group == "api" and not path.name.startswith("app"):
                continue
            modules[f"{group}/{path.name}"] = path
    packet = {"schema": "SMWORLD_SOURCE_REGISTRY_V1", "source_kind": "static_source_definition",
              "execution_authority": False, "physical_action_authority": False,
              "runtime_activity": "unknown", "generated_at": time.time()}
    if not module_id:
        packet["modules"] = [{"id": key, "name": path.stem, "loaded": bool(getattr(sys.modules.get(path.stem), "__file__", None) and Path(sys.modules[path.stem].__file__).resolve() == path.resolve())} for key, path in modules.items()]
        return packet
    if module_id not in modules or type(offset) is not int or not 0 <= offset <= 100000:
        raise ValueError("unknown_module_or_offset")
    path = modules[module_id]
    st = path.stat()
    if st.st_size > 2_000_000:
        raise ValueError("source_limit")
    rows = _world_source_symbols(str(path), st.st_mtime_ns, st.st_size)
    if path.stat().st_mtime_ns != st.st_mtime_ns:
        raise ValueError("source_changed_during_inspection")
    occurrences = {}
    identified = []
    for row in rows:
        key = (row["kind"], row["symbol"])
        occurrences[key] = occurrences.get(key, 0) + 1
        if offset <= len(identified) < offset + 100:
            identified.append({**row, "id": f"{module_id}:{row['kind']}:{row['symbol']}:{occurrences[key]}"})
        else:
            identified.append(None)
    packet.update(module_id=module_id, total=len(rows), offset=offset,
                  symbols=[row for row in identified if row is not None],
                  next_offset=offset+100 if offset+100 < len(rows) else None)
    return packet


# User-selected Matrix population target. This is configuration, not a live
# census or authority credential. AgentX inclusion remains unresolved.
_MATRIX_POPULATION = (
    ("A", "Virtual Humans", 75),
    ("B", "Mechanical Humanoids", 10),
    ("C", "Synthetic Humans", 5),
    ("D", "Specialized Robots", 5),
    ("E", "Disembodied AI", 5),
)


# The browser owns the existing local civilization and its academy checkpoint.
# CORE owns the versioned, display-only policy contract; it neither starts an
# autonomous process nor accepts browser rewards as verified cognitive memory.
_WORLD_GOAL_DEFINITIONS = (
    ("work", "Earn livelihood and practise a profession", "livelihood", 1.10),
    ("social", "Seek a mutually available nearby citizen", "social", 1.00),
    ("market", "Investigate local supplies and trade", "supplies", 0.90),
    ("travel", "Explore unfamiliar reachable surroundings", "curiosity", 0.90),
    ("rest", "Recover from simulated fatigue", "fatigue", 1.15),
    ("research", "Observe a research site and practise a skill", "curiosity", 0.85),
)
_WORLD_THEME_EVIDENCE = (
    ("matrix", "Pattern, numerical and synthetic glyph observation", "local_context", "Code emergence visualizes existing World state; synthetic glyph evidence uses existing independently benchmarked OCR retention; no verified real-world recognition."),
    ("tron", "Grid navigation and game strategy", "hypothesis_only", "Aggregate practice is not a world navigation result."),
    ("dark", "Voyager flight and Pathfinder World routing practice", "hypothesis_only", "Local simulated flight outcomes; real network transfer requires independent benchmarks."),
    ("light", "Civilization, weather and resource observations", "local_context", "The existing local civilization owns its economy and citizen identities."),
    ("skynet", "System and network visualization", "unmapped", "No standalone transfer metric is exposed."),
    ("hal2000", "Conditional and operational visualization", "unmapped", "No standalone transfer metric is exposed."),
    ("vibrant", "Creative visual practice", "hypothesis_only", "No validated World creative transfer is implied."),
    ("wargames", "Games, maze navigation, logic and language practice", "bounded_trial", "Individual maze-policy results may bias a steering trial; outcome must be measured in World."),
    ("hacktheplanet", "Rotating closed cryptology lessons and integrity verification", "local_context", "Eligible public integrity fixtures may be independently replayed and retained in Synapes with explicit consent; no production cryptographic authority."),
)


@dataclass(frozen=True)
class WorldAutonomyPolicy:
    """Bounded configuration of a simulation-only decision process.

    Selection and locomotion are deliberately separate: a goal is a reason to
    act, a route is merely a temporary geometric solution. The browser may
    select a different goal after an unsuccessful attempt. This contract does
    not authorize host actions, training promotion, finance or device access.
    """

    active_population_ceiling: Optional[int] = None
    exploration_probability: float = 0.18
    outcome_learning_rate: float = 0.22
    max_goal_history: int = 12
    max_site_memory: int = 64
    minimum_think_seconds: float = 0.75
    maximum_replan_attempts: int = 5
    evidence_minimum_trials: int = 3
    default_autonomous: bool = True

    def __post_init__(self) -> None:
        if self.active_population_ceiling is not None and (type(self.active_population_ceiling) is not int or not 1 <= self.active_population_ceiling <= 10**9):
            raise ValueError("invalid legacy advisory population limit")
        if not 0.0 < self.exploration_probability <= 0.5:
            raise ValueError("invalid exploration probability")
        if not 0.0 < self.outcome_learning_rate <= 0.5:
            raise ValueError("invalid learning rate")
        if not 1 <= self.max_goal_history <= 12 or not 6 <= self.max_site_memory <= 64:
            raise ValueError("unbounded decision memory")
        if not 0.25 <= self.minimum_think_seconds <= 10.0:
            raise ValueError("invalid decision interval")
        if not 1 <= self.maximum_replan_attempts <= 5:
            raise ValueError("unbounded replanning")
        if not 3 <= self.evidence_minimum_trials <= 64:
            raise ValueError("invalid evidence threshold")

    def packet(self) -> Dict[str, Any]:
        """A fresh, bounded data packet, never a command or authority token."""
        return {
            "schema": "SMWORLD_AUTONOMY_POLICY_V1",
            **asdict(self),
            "population_owner": "existing_theme_civilization",
            "population_semantics": "one_existing_citizen_one_agent",
            "target_population_is_future": True,
            "agentx_separate_from_citizen_census": True,
            "decision_method": "bounded_seeded_utility_with_outcome_feedback",
            "decision_memory_scope": "local_session_and_optional_existing_theme_checkpoint",
            "goal_catalog": [
                {"id": goal, "description": description, "need": need, "weight": weight}
                for goal, description, need, weight in _WORLD_GOAL_DEFINITIONS
            ],
            "theme_transfer": [
                {"theme": theme, "domain": domain, "status": status, "limitation": limitation}
                for theme, domain, status, limitation in _WORLD_THEME_EVIDENCE
            ],
            "learning_boundary": {
                "navigation_success": "actual_reached_destination",
                "social_success": "observed_nearby_encounter",
                "activity_success": "observed_arrival_or_dwell_not_productivity",
                "game_evidence": "prior_for_trial_not_verified_competence",
                "core_promotion": "existing_explicit_consent_and_governed_verification_only",
                "virtual_memory_only": True,
                "external_execution": False,
            },
            "execution_authority": False,
            "physical_action_authority": False,
        }


def world_autonomy_profile() -> Dict[str, Any]:
    """Backend-owned decision configuration; no new route or world instance."""
    return WorldAutonomyPolicy().packet()


def evaluate_world_navigation_evidence(*, trials: int, successes: int,
                                       theme_trials: int = 0) -> Dict[str, Any]:
    """Classify a bounded simulation result without promoting it to CORE.

    Counts represent observed outcomes from the caller, not trusted receipts.
    Reject impossible counts rather than silently certifying them. A Wilson
    interval gives uncertainty even when every observed attempt succeeds.
    No file writes, training calls, external I/O or privilege changes occur.
    """
    import math
    for value in (trials, successes, theme_trials):
        if type(value) is not int or not 0 <= value <= 1_000_000:
            raise ValueError("invalid bounded outcome count")
    if successes > trials:
        raise ValueError("success count exceeds trials")
    policy = WorldAutonomyPolicy()
    if trials:
        p = successes / trials
        z = 1.96
        denominator = 1 + z * z / trials
        center = (p + z * z / (2 * trials)) / denominator
        margin = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denominator
        interval = [max(0.0, center - margin), min(1.0, center + margin)]
    else:
        p, interval = None, None
    return {
        "schema": "SMWORLD_NAVIGATION_EVIDENCE_V1",
        "trials": trials, "successes": successes, "theme_trials": theme_trials,
        "success_fraction": p, "wilson_95": interval,
        "classification": "local_observation_unverified" if trials >= policy.evidence_minimum_trials else "insufficient_world_trials",
        "theme_transfer_proven": False,
        "production_learning_authority": False,
        "execution_authority": False,
    }


def world_regional_infrastructure_profile() -> Dict[str, Any]:
    """Describe the S13 regional economy owned by the existing local civilization.

    This is a read-only capability and unit contract. Browser observations are
    not trusted receipts, physical measurements, or authorization tokens.
    """
    return {
        "schema": "SMWORLD_REGIONAL_INFRASTRUCTURE_V1",
        "owner": "existing_theme_civilization",
        "region_count": 3,
        "region_semantics": "synthetic_factions_not_real_nations",
        "commodities": ["food", "wood", "ore", "tools", "goods"],
        "currency": "existing_local_simulated_credits",
        "price_method": "bounded_inventory_scarcity_quote",
        "settlement": "atomic_stock_and_credit_transfer",
        "trade_interval_ticks": 8,
        "max_trade_units": 8,
        "max_recent_receipts": 24,
        "utility_units": "normalized_simulation_units_per_economic_tick",
        "water_capacity": {"raw": 480, "clean": 240, "waste": 320},
        "energy_storage_capacity": 120,
        "energy_sources": ["solar", "wind", "hydro", "baseline_simulated_generation"],
        "utility_effects": ["industrial_yield", "water_shortage_health"],
        "investment": {"interval_ticks": 48, "max_water_level": 64, "max_grid_level": 64,
                       "cost": "12 credits, 3 tools, 2 goods times next level", "funding": "existing treasury and stock sinks"},
        "persistence": "existing_bounded_theme_checkpoint_optional_extension",
        "physical_model_validated": False,
        "real_currency": False,
        "execution_authority": False,
        "physical_action_authority": False,
    }


def evaluate_world_utility_balance(before: Dict[str, Any], after: Dict[str, Any]) -> Dict[str, Any]:
    """Check stock identities of a submitted normalized utility observation.

    No writes, no external verification, and no promotion of simulated evidence.
    Water consumed minus wastewater return leaves the modeled system. Energy
    supplied, storage delta, conversion loss and curtailed energy must balance.
    """
    def quantity(row: Dict[str, Any], key: str, limit: int = 100000) -> int:
        value = row.get(key)
        if type(value) is not int or not 0 <= value <= limit:
            raise ValueError("invalid utility observation: " + key)
        return value
    water_before = sum(quantity(before, k) for k in ("raw", "clean", "waste"))
    water_after = sum(quantity(after, k) for k in ("raw", "clean", "waste"))
    used = quantity(after, "waterServed")
    water_residual = water_before + quantity(after, "rain") - quantity(after, "runoff") - quantity(after, "waterDischarge") - (used - used * 3 // 4) - water_after
    energy_residual = quantity(before, "battery") + quantity(after, "generated") - quantity(after, "served") - quantity(after, "battery") - quantity(after, "energyLoss") - quantity(after, "spill")
    bounds = all(quantity(after, k) <= limit for k, limit in (("raw", 480), ("clean", 240), ("waste", 320), ("battery", 120)))
    service_bounds = quantity(after, "served") <= quantity(after, "demand") and used <= quantity(after, "waterDemand")
    return {"schema": "SMWORLD_UTILITY_BALANCE_V1", "water_residual": water_residual, "energy_residual": energy_residual,
            "balanced": water_residual == 0 and energy_residual == 0 and bounds and service_bounds,
            "classification": "caller_reported_simulation_check", "physical_model_validated": False,
            "execution_authority": False, "production_learning_authority": False}


def world_citizen_memory_profile() -> Dict[str, Any]:
    """Describe the bounded browser-owned evidence format, not a permission grant."""
    return {
        "schema": "SMWORLD_CITIZEN_MEMORY_V1",
        "binding": "existing_citizen_slot_and_generation",
        "primary_slot": 48,
        "max_minds": None,
        "max_relationships": None,
        "max_raw_bytes": 2000000,
        "storage_budget_unit": "checkpoint_characters",
        "encoding": "legacy_binary_base64_or_versioned_wide_identity_json",
        "retained": ["seed", "quantized_needs", "goal_preferences", "outcome_counts", "observed_contacts"],
        "not_retained": ["pending_routes", "arbitrary_dialogue_text", "credentials", "site_strings"],
        "storage_owner": "existing_theme_learning_checkpoint",
        "retention_control": "existing_theme_scene_remember_learning",
        "evidence_classification": "local_simulation_observation_unverified",
        "production_learning_authority": False,
        "execution_authority": False,
        "physical_action_authority": False,
    }


# This is a visual construction contract, not a structural engineering standard.
_WORLD_BUILDING_STYLES = (
    ("courtyard", 2, 2, 4, "flat"),
    ("terrace", 3, 2, 6, "stepped"),
    ("arcade", 2, 1, 3, "canopy"),
    ("vertical", 4, 3, 7, "spine"),
    ("solar", 4, 2, 5, "solar"),
    ("civic", 2, 1, 3, "civic"),
)


def world_construction_profile() -> Dict[str, Any]:
    """Describe a bounded family of original procedural buildings.

    The existing civilization determines which plots exist. The renderer may
    select a design within each plot, never occupy a new collision cell or
    create resources. Values are scene units rather than fabrication dimensions.
    """
    return {
        "schema": "SMWORLD_CONSTRUCTION_V1",
        "plot_width": 1.2,
        "maximum_footprint": 1.08,
        "maximum_floors": 7,
        "maximum_parts_per_plot": 64,
        "styles": [
            {"id": key, "minimum_era": era, "minimum_floors": low,
             "maximum_floors": high, "roof": roof}
            for key, era, low, high, roof in _WORLD_BUILDING_STYLES
        ],
        "selection": "deterministic_site_kind_era_and_faction",
        "geometry_owner": "existing_world_plot_layout",
        "structural_validation": False,
        "physical_action_authority": False,
        "execution_authority": False,
    }


def evaluate_world_building_design(design: Dict[str, Any]) -> Dict[str, Any]:
    """Independently check a proposed visual plot plan with LogicCalc geometry.

    The caller may submit only the bounded shape parameters. This is a scene
    envelope test, not a building-code, load, material or real-world approval.
    No data is retained or promoted into a cognitive dataset.
    """
    import math
    from SarahMemoryLogicCalc import sml_vector_magnitude
    if not isinstance(design, dict):
        raise ValueError("invalid building design")
    floors = design.get("floors")
    if type(floors) is not int or not 1 <= floors <= 7:
        raise ValueError("invalid floor count")
    values = []
    for key in ("width", "depth", "floorHeight"):
        value = design.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 < value <= 10:
            raise ValueError("invalid building dimension: " + key)
        values.append(value)
    width, depth, floor_height = values
    envelope = world_construction_profile()["maximum_footprint"]
    diagonal = sml_vector_magnitude(width, depth)
    inside = (width <= envelope and depth <= envelope and
              diagonal <= sml_vector_magnitude(envelope, envelope) + 1e-9 and
              .50 <= floor_height <= .70)
    return {"schema": "SMWORLD_BUILDING_EVIDENCE_V1", "scene_envelope_pass": inside,
            "footprint_diagonal": diagonal, "scene_floor_height": floor_height,
            "scene_height": floors * floor_height, "math_owner": "SarahMemoryLogicCalc.sml_vector_magnitude",
            "physical_model_validated": False, "execution_authority": False,
            "production_learning_authority": False}


def evaluate_world_creative_preview(design: Dict[str, Any]) -> Dict[str, Any]:
    """Evaluate a proposed visual building, not the physical or live world.

    Existing plot size, styles and floor/part budgets remain authoritative.
    The candidate carries no world-write, learning or execution permission.
    """
    denied = {"ok": False, "schema": "SMWORLD_CREATIVE_PREVIEW_V1", "execution_authority": False,
              "world_mutation_authority": False, "production_learning_authority": False, "physical_model_validated": False}
    keys = {"style", "floors", "width", "depth", "floorHeight", "parts", "era"}
    if not isinstance(design, dict) or set(design) != keys:
        return {**denied, "reason": "invalid_design_fields"}
    profile = world_construction_profile()
    style = next((s for s in profile["styles"] if s["id"] == design.get("style")), None)
    if not style or type(design["era"]) is not int or not style["minimum_era"] <= design["era"] <= 100:
        return {**denied, "reason": "style_or_era_not_available"}
    if type(design["parts"]) is not int or not 1 <= design["parts"] <= profile["maximum_parts_per_plot"]:
        return {**denied, "reason": "part_budget_exceeded"}
    if type(design["floors"]) is not int or not style["minimum_floors"] <= design["floors"] <= style["maximum_floors"]:
        return {**denied, "reason": "floor_budget_exceeded"}
    try:
        geometry = evaluate_world_building_design(design)
    except Exception:
        return {**denied, "reason": "geometry_invalid_or_unavailable"}
    if geometry.get("scene_envelope_pass") is not True:
        return {**denied, "reason": "geometry_outside_existing_plot"}
    return {**denied, "ok": True, "status": "simulation_preview_only", "geometry": geometry,
            "design": {k: design[k] for k in sorted(keys)}, "roof": style["roof"],
            "requires_renderer_validation": True, "requires_existing_world_governance": True}


def experiment_media_scene_design(proof):
    """Compare three original virtual construction variants; no live world writes."""
    from SarahMemoryCanvasStudio import design_from_verified_media_ratio, render_verified_scene_mesh
    draft = design_from_verified_media_ratio(proof)
    denied = {"ok": False, "execution_authority": False, "world_mutation_authority": False,
              "physical_model_validated": False, "reason": "scene_design_unavailable"}
    if draft.get("ok") is not True:
        return denied
    base = draft["design"]
    trials = []
    # Each simulated evaluator has the same plot and budget; only dimensions vary.
    for index, scale in enumerate((0.75, 0.9, 1.0)):
        design = dict(base, width=base["width"]*scale, depth=base["depth"]*scale)
        evidence = evaluate_world_creative_preview(design)
        if evidence.get("ok") is not True:
            continue
        area = design["width"]*design["depth"]
        trials.append({"agent": "scene-evaluator-"+str(index+1), "scale":scale,
                       "area":area, "design":evidence["design"], "geometry":evidence["geometry"]})
    if not trials:
        return denied
    best = max(trials, key=lambda row: row["area"])
    artifact = render_verified_scene_mesh(proof,best["design"])
    measurement = verify_media_scene_mesh(artifact,best["design"])
    if measurement.get("ok") is not True:
        return {**denied,"reason":"scene_mesh_verification_failed"}
    return {"ok": True, "scope":"isolated_scene_experiment_only", "trials":trials,
            "artifact":artifact,"artifact_measurement":measurement,
            "selected":best, "objective":"maximize virtual footprint inside existing envelope",
            "execution_authority":False, "world_mutation_authority":False,
            "physical_model_validated":False, "production_learning_authority":False}


def verify_media_scene_mesh(artifact, design):
    """Read back geometry, exact topology and content hash; no simulation-to-fact promotion."""
    import math
    denied={"ok":False,"scope":"virtual_scene_mesh_only","execution_authority":False}
    try:
        if not isinstance(artifact,dict) or artifact.get("ok") is not True or artifact.get("format")!="obj":return denied
        data=artifact["content"]
        if not isinstance(data,str) or len(data)>1000 or hashlib.sha256(data.encode("ascii")).hexdigest()!=artifact.get("sha256"):return denied
        lines=data.splitlines()
        if lines[:2]!=["# SarahMemory original virtual footprint mesh; not physical engineering","o SarahMemoryScene"] or len(lines)!=16:return denied
        points=[]
        for line in lines[2:10]:
            fields=line.split()
            if len(fields)!=4 or fields[0]!="v":return denied
            p=tuple(float(n) for n in fields[1:]);
            if not all(math.isfinite(n) for n in p):return denied
            points.append(p)
        w,d,h=(design[k] for k in ("width","depth","floorHeight"))
        expected=[(-w/2,0,-d/2),(w/2,0,-d/2),(w/2,0,d/2),(-w/2,0,d/2),(-w/2,h,-d/2),(w/2,h,-d/2),(w/2,h,d/2),(-w/2,h,d/2)]
        if not all(math.isclose(a,b,rel_tol=0,abs_tol=1e-9) for point,target in zip(points,expected) for a,b in zip(point,target)):return denied
        if lines[10:]!=["f 1 2 3 4","f 5 8 7 6","f 1 5 6 2","f 2 6 7 3","f 3 7 8 4","f 4 8 5 1"]:return denied
        measured=[max(p[i] for p in points)-min(p[i] for p in points) for i in range(3)]
        return {**denied,"ok":True,"vertices":8,"faces":6,"width":measured[0],"height":measured[1],"depth":measured[2],"physical_model_validated":False}
    except (KeyError,TypeError,ValueError,OverflowError):return denied


def world_hardware_profile(snapshot: Optional[Dict[str, Any]] = None,
                           passport: Optional[Dict[str, Any]] = None,
                           plan: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Privacy-minimized projection of existing Hi/Adaptive observations.

    The caller owns evidence acquisition. No probing, subprocesses, hardware
    mutation, clock changes, file writes or execution decisions occur here.
    Unavailable observations stay null. A cached inventory is not live GPU
    telemetry, and a server passport is not browser GPU evidence.
    """
    import math
    def obj(x: Any) -> Dict[str, Any]:
        return x if isinstance(x, dict) else {}
    def text(x: Any) -> Optional[str]:
        if not isinstance(x, str):
            return None
        x = " ".join(x.split())[:160]
        return x if x and not x.lower().startswith("unknown") else None
    def number(x: Any, upper: float = 1e9) -> Optional[float]:
        if type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= upper:
            return None
        return x
    snap = obj(snapshot)
    body = obj(snap.get("body")) if snap.get("ok") is True else {}
    cpu, ram, gpu = (obj(body.get(k)) for k in ("cpu", "ram", "gpu"))
    pp = obj(passport)
    valid_pp = pp.get("ok") is True and pp.get("execution_authority") is False
    capacity = obj(pp.get("capacity")) if valid_pp else {}
    pressure = obj(pp.get("pressure")) if valid_pp else {}
    p = obj(plan)
    mode = p.get("mode") if p.get("ok") is True and p.get("execution_authority") is False else None
    # Respect Adaptive's pressure guard; unknown evidence is conservative.
    known = bool(valid_pp and pp.get("unknown_machine") is False and body)
    guarded = mode in ("PRESSURE_GUARDED", "PRESSURE_RECOVERY", "SAFE_DISCOVERY")
    load = [v for v in (number(pressure.get("cpu_percent"), 100),
                        number(pressure.get("memory_percent"), 100)) if v is not None]
    if not known or len(load) != 2 or mode is None or guarded or max(load) >= 78:
        level, vm_ms, think, scale = "conservative", .5, 1.5, .67
    elif max(load) >= 60 or pp.get("machine_class") in ("survival", "constrained"):
        level, vm_ms, think, scale = "balanced", .75, 1.0, .85
    else:
        level, vm_ms, think, scale = "normal", 1.5, .75, 1.0
    return {
        "schema": "SMWORLD_HARDWARE_V1", "inventory_available": bool(body),
        "inventory_timestamp": text(snap.get("timestamp")) if body else None,
        "inventory_source": "SarahMemoryHi.same_boot_snapshot" if body else None,
        "compute_source": "SarahMemoryAdaptive.compute_passport" if valid_pp else None,
        "compute_timestamp": text(pp.get("generated_at")) if valid_pp else None,
        "cpu": {"name": text(cpu.get("name")), "threads": number(capacity.get("logical_cpu"), 4096),
                "cores": number(cpu.get("physical_cores"), 4096), "load_percent": number(pressure.get("cpu_percent"), 100)},
        "motherboard": text(body.get("motherboard")),
        "ram": {"total_mb": number(capacity.get("ram_total_mb")), "available_mb": number(capacity.get("ram_available_mb")),
                "load_percent": number(pressure.get("memory_percent"), 100), "inventory_gb": number(ram.get("total_gb"))},
        "gpu": {"name": text(gpu.get("name")), "driver": text(gpu.get("driver")),
                "vram_total_mb": number(gpu.get("vram_total_mb")), "vram_free_mb_at_inventory": number(gpu.get("vram_free_mb")),
                "load_percent_at_inventory": number(gpu.get("utilization_pct"), 100)},
        "machine_class": text(pp.get("machine_class")) if valid_pp else None,
        "adaptive_mode": text(mode), "resource_policy": {"level": level, "vm_slice_ms": vm_ms,
            "minimum_think_seconds": think, "resolution_scale_ceiling": scale},
        "native_graphics_api_verified": False,
        "clock_mutation_allowed": False, "execution_authority": False,
        "physical_action_authority": False,
    }


# S19: visual environment policy. The existing civilization remains the sole
# owner of its tick, resources, citizens, collision cells and checkpoint.
# R12 day clock: 300 one-second steps; four 600-tick seasons per citizen year.
def world_environment_profile() -> Dict[str, Any]:
    """Bounded original scene parameters; not a surveyed climate or forecast."""
    return {
        "schema": "SMWORLD_ENVIRONMENT_V1",
        "day_ticks": 300,
        "season_ticks": 600,
        "seasons": ["spring", "summer", "autumn", "winter"],
        "forest_seed": 314159,
        "broadleaf_percent": 42,
        "maximum_tree_parts": 4,
        "maximum_forest_batches": 3,
        "maximum_tree_footprint": 1.08,
        "rain_reference": 16,
        "source": "existing_theme_civilization_tick_and_normalized_utility_rain",
        "geography": "synthetic_local_region",
        "physical_model_validated": False,
        "execution_authority": False,
        "physical_action_authority": False,
    }


def evaluate_world_weather(*, tick: int, region: int = 0) -> Dict[str, Any]:
    """Synthetic, replayable weather fronts, not a physical climate or forecast."""
    if type(tick) is not int or not 0 <= tick <= 1_000_000_000 or type(region) is not int or not 0 <= region <= 2:
        raise ValueError("invalid weather coordinates")
    return evaluate_world_zone_weather(tick=tick, zone=(5, 17, 9)[region])


def evaluate_world_zone_weather(*, tick: int, zone: int) -> Dict[str, Any]:
    """Synthetic traveling weather front, independently replayable; not a physical forecast."""
    if type(tick) is not int or not 0 <= tick <= 1_000_000_000 or type(zone) is not int or not 1 <= zone <= 49:
        raise ValueError("invalid zone weather coordinates")
    grid = ((36,10,11,12,13,14,43),(37,15,1,2,3,16,44),(38,17,4,5,6,18,45),(39,19,7,8,9,20,46),(40,21,22,23,24,25,47),(41,26,27,28,29,30,48),(42,31,32,33,34,35,49))
    z,x = next((r,c) for r,row in enumerate(grid) for c,n in enumerate(row) if n==zone)
    season = (tick // 600) % 4
    front = (tick + (6-x)*24) // 96
    mask = 0xffffffff
    h = (((front+1)*0x9e3779b9)^((z+17)*0x85ebca6b)) & mask
    h = ((h^(h>>16))*0x7feb352d) & mask
    h = ((h^(h>>15))*0x846ca68b) & mask
    roll = (h^(h>>16)) % 100
    wet = min(95,max(4,(12, 9, 57, 65, 27, 40, 34, 45, 30, 10, 11, 26, 62, 48, 18, 53, 75, 30, 58, 30, 38, 48, 55, 62, 25, 58, 52, 62, 55, 55, 60, 62, 68, 65, 62, 32, 30, 32, 35, 73, 62, 65, 55, 32, 38, 36, 51, 60, 65)[zone-1]+(8,0,4,-4)[season]))
    storm = 2 if zone==2 else 9 if season==1 else 5
    kind = 3 if roll<storm else 2 if roll<wet else 1 if roll<wet+25 else 0
    temperature = (34, 30, -8, 25, 18, 10, 20, 22, 18, 38, 29, 27, -17, -12, 31, 6, 29, 16, 19, 18, 20, 23, 18, 25, 19, 26, 27, 21, 24, 20, 22, 21, 15, 19, 20, 20, 20, 19, 24, 27, 21, 19, 9, 20, 18, 22, 23, 23, 19)[zone-1]+(0,10,1,-10)[season]+roll%7-3
    snow = temperature<=0 and kind>=2
    wind = 3+roll%9+(18 if kind==3 else 6 if kind==2 else 0)
    fog = kind!=3 and wet>=45 and roll%11==0
    heat,cold = temperature>=40,temperature<=-15
    name = ("clear","cloudy","rain","storm")[kind]
    return {"zone":zone,"kind":kind,"name":name,"rain":12 if kind==3 else 5 if kind==2 else 0,"cover":(.12,.65,.85,1)[kind],"precipitation":1 if kind==3 else .58 if kind==2 else 0,"front":front,"snow":snow,"temperature":temperature,"season":season,"wind":wind,"fog":fog,"heat":heat,"cold":cold,"condition":"snow" if snow else "fog" if fog else "heatwave" if heat else "cold spell" if cold else name}


def evaluate_world_environment(*, tick: int, rain: Optional[int] = None) -> Dict[str, Any]:
    """Evaluate the display clock and bounded cloud cover from caller evidence.

    Rain is a normalized utility input, not millimeters or observed weather.
    Missing rainfall remains unknown; no fabricated measurement is returned.
    Daylight uses the same daylight interval as existing utility generation.
    """
    import math
    if type(tick) is not int or not 0 <= tick <= 1_000_000_000:
        raise ValueError("invalid civilization tick")
    if rain is not None and (type(rain) is not int or not 0 <= rain <= 100000):
        raise ValueError("invalid normalized rain observation")
    policy = world_environment_profile()
    day = tick % policy["day_ticks"]
    phase = day * 48 / policy["day_ticks"]
    season = (tick // policy["season_ticks"]) % 4
    daylight = max(0.0, math.sin(math.pi * (phase - 12) / 24)) if 12 <= phase <= 36 else 0.0
    return {
        "schema": "SMWORLD_ENVIRONMENT_SAMPLE_V1",
        "tick": tick, "day_tick": day, "season_index": season,
        "season": policy["seasons"][season], "daylight": daylight,
        "weather": evaluate_world_weather(tick=tick),
        "rain": rain, "cloud_cover": None if rain is None else min(1.0, rain / policy["rain_reference"]),
        "classification": "synthetic_visual_projection", "execution_authority": False,
        "physical_action_authority": False,
    }


def evaluate_world_tree(*, x: int, z: int) -> Dict[str, Any]:
    """Repeatable decorative tree geometry for an already allocated tree cell.

    Does not declare the cell occupied, create a species or change navigation.
    Dimensions are scene units. Both render variants use four or fewer parts.
    """
    if any(type(v) is not int or not -4096 <= v <= 4096 for v in (x, z)):
        raise ValueError("invalid local tree cell")
    policy = world_environment_profile()
    h = (((x + 4096) * 73856093) ^ ((z + 4096) * 19349663) ^ policy["forest_seed"]) & 0xffffffff
    broadleaf = h % 100 < policy["broadleaf_percent"]
    return {
        "kind": "broadleaf" if broadleaf else "conifer",
        "height": 1.35 + ((h >> 8) % 9) * 0.12,
        "radius": 0.34 + ((h >> 16) % 5) * 0.04,
        "variant": (h >> 24) % 5,
        "parts": 4, "execution_authority": False,
        "physical_action_authority": False,
    }


# Roadmap is descriptive, not a claim of completed integrations. Keep ownership
# boundaries explicit rather than start a second civilization inside CORE.
_WORLD_EXPANSION_WORKSTREAMS = (
    ("environment", "Graphics, terrain, water, lighting and vegetation", "visual_rain_night_terrain_partial"),
    ("planetary", "Thirty-five contiguous local biomes; original twenty-five retained", "expanded_25_zone_terrain_candidate"),
    ("citizens", "Identity, embodiment, relationships and population", "partial_existing"),
    ("activities", "Daily activities, occupations and quests", "observed_quest_journal_partial"),
    ("audio_social", "Original music, audible dialogue and communication", "local_score_and_mixer_partial"),
    ("economy", "Regional resources, industry and virtual accounting", "partial_existing"),
    ("transport", "Vehicles, Earth-only portals and passports", "planned"),
    ("government", "Civil government, courts and simulated diplomacy", "session_elections_advisory_partial"),
    ("ecology", "Wildlife, ecosystems and separate fantasy layers", "wildlife_gait_partial"),
    ("utilities", "Water, energy and environmental stewardship", "partial_existing"),
    ("science", "Evidence, inventions and virtual-to-real evaluation", "partial_existing"),
    ("creative", "Governed creative learning and native diffusion", "planned"),
    ("computing", "Bounded virtual CPUs and games", "partial_existing"),
    ("interaction", "Manual/autonomous exploration, Chat and XR", "partial_existing"),
    ("governance", "Persistence, security, performance and verification", "partial_existing"),
)


def world_geography_profile() -> Dict[str, Any]:
    """Read-only synthetic terrain contract. Does not mutate the live World."""
    return {"schema": "SMWORLD_NINE_ZONE_V1", "bounds": [-282, 305, -190, 369], "zone_count": 49, "layout_version": 4,
            "central_bounds": [-30, 53, -30, 49], "zone_cells": [84, 80],
            "zones": [{'id': 1, 'key': 'hotzone', 'name': 'Hotzone', 'biome': 'volcanic', 'cell': {'x': -78, 'z': -70}, 'color': '#78564a', 'resources': ['obsidian', 'basalt', 'sulfur', 'geothermal heat'], 'discoveries': ['buried settlements', 'volcanic artifacts'], 'roles': [2, 3, 6]}, {'id': 2, 'key': 'desert', 'name': 'Desert Plains', 'biome': 'arid', 'cell': {'x': 6, 'z': -70}, 'color': '#c6ae70', 'resources': ['silica', 'sandstone', 'gypsum', 'solar energy'], 'discoveries': ['fossils', 'ancient tablets', 'trade routes'], 'roles': [2, 3, 8]}, {'id': 3, 'key': 'winter', 'name': 'Winter City', 'biome': 'alpine', 'cell': {'x': 90, 'z': -70}, 'color': '#d9e5ec', 'resources': ['ice', 'freshwater', 'cold air'], 'discoveries': ['glacial artifacts', 'ice cores'], 'roles': [3, 5, 6]}, {'id': 4, 'key': 'wilderness', 'name': 'Wilderness', 'biome': 'forest', 'cell': {'x': -78, 'z': 10}, 'color': '#416b3b', 'resources': ['timber', 'rubber', 'botanical compounds'], 'discoveries': ['hidden ruins', 'simulated organisms'], 'roles': [1, 3, 7, 8]}, {'id': 5, 'key': 'metro', 'name': 'Megacybertropolis', 'biome': 'temperate', 'cell': {'x': 6, 'z': 10}, 'color': '#759343', 'resources': ['manufactured goods', 'knowledge'], 'discoveries': ['archives', 'museums'], 'roles': [3, 4, 10, 11]}, {'id': 6, 'key': 'highlands', 'name': 'Highlands', 'biome': 'mountain', 'cell': {'x': 90, 'z': 10}, 'color': '#878478', 'resources': ['iron ore', 'copper', 'rare-earth-bearing ore', 'quartz'], 'discoveries': ['ancient mines', 'geological samples'], 'roles': [2, 3, 6]}, {'id': 7, 'key': 'agriculture', 'name': 'Agriculture', 'biome': 'farmland', 'cell': {'x': -78, 'z': 90}, 'color': '#93a453', 'resources': ['fertile soil', 'crops', 'livestock'], 'discoveries': ['irrigation ruins', 'ancient farming tools'], 'roles': [0, 8, 11]}, {'id': 8, 'key': 'maritime', 'name': 'Maritime', 'biome': 'coast', 'cell': {'x': 6, 'z': 90}, 'color': '#a8a77d', 'resources': ['salt', 'marine resources', 'imported cargo'], 'discoveries': ['shipwrecks', 'navigation artifacts'], 'roles': [5, 9, 11]}, {'id': 9, 'key': 'space_industry', 'name': 'Space & Industry', 'biome': 'industrial', 'cell': {'x': 90, 'z': 90}, 'color': '#819099', 'resources': ['refined metals', 'silicon', 'composites'], 'discoveries': ['historical machinery', 'aviation artifacts'], 'roles': [2, 3, 5, 6, 11]}, {'id': 10, 'key': 'volcanic_frontier', 'name': 'Volcanic Wasteland', 'biome': 'volcanic', 'cell': {'x': -162, 'z': -150}, 'color': '#70534b', 'resources': ['basalt', 'geothermal heat'], 'discoveries': ['lava fields', 'mineral samples'], 'roles': [2, 3, 6]}, {'id': 11, 'key': 'ancient_civilizations', 'name': 'Ancient Civilizations', 'biome': 'arid', 'cell': {'x': -78, 'z': -150}, 'color': '#ba9966', 'resources': ['sandstone', 'clay'], 'discoveries': ['buried settlements', 'artifacts'], 'roles': [2, 3, 8]}, {'id': 12, 'key': 'savanna', 'name': 'Savanna & Wildlife', 'biome': 'farmland', 'cell': {'x': 6, 'z': -150}, 'color': '#a3a65c', 'resources': ['grassland', 'wildlife'], 'discoveries': ['habitat surveys'], 'roles': [0, 3, 7]}, {'id': 13, 'key': 'arctic_glaciers', 'name': 'Arctic Glaciers', 'biome': 'alpine', 'cell': {'x': 90, 'z': -150}, 'color': '#c6dce7', 'resources': ['ice', 'freshwater'], 'discoveries': ['ice cores'], 'roles': [3, 5]}, {'id': 14, 'key': 'frozen_frontier', 'name': 'Frozen Frontier', 'biome': 'alpine', 'cell': {'x': 174, 'z': -150}, 'color': '#dce8ed', 'resources': ['freshwater', 'minerals'], 'discoveries': ['historic expeditions'], 'roles': [2, 3, 6]}, {'id': 15, 'key': 'geothermal_industries', 'name': 'Geothermal Industries', 'biome': 'industrial', 'cell': {'x': -162, 'z': -70}, 'color': '#887164', 'resources': ['geothermal heat', 'minerals'], 'discoveries': ['thermal engineering trials'], 'roles': [2, 3, 5, 6]}, {'id': 16, 'key': 'alpine_wilderness', 'name': 'Alpine Wilderness', 'biome': 'mountain', 'cell': {'x': 174, 'z': -70}, 'color': '#a2a8a2', 'resources': ['stone', 'alpine timber'], 'discoveries': ['geological samples'], 'roles': [1, 3, 8]}, {'id': 17, 'key': 'rainforest_preserve', 'name': 'Rainforest Preserve', 'biome': 'forest', 'cell': {'x': -162, 'z': 10}, 'color': '#315f43', 'resources': ['timber', 'botanical compounds'], 'discoveries': ['ecosystem discoveries'], 'roles': [1, 3, 7, 8]}, {'id': 18, 'key': 'mining_refineries', 'name': 'Mining & Refineries', 'biome': 'industrial', 'cell': {'x': 174, 'z': 10}, 'color': '#80838d', 'resources': ['ore', 'refined metals'], 'discoveries': ['mineral surveys'], 'roles': [2, 3, 5, 6, 8]}, {'id': 19, 'key': 'freshwater_lakes', 'name': 'Freshwater Lakes', 'biome': 'coast', 'cell': {'x': -162, 'z': 90}, 'color': '#73978c', 'resources': ['freshwater', 'fish'], 'discoveries': ['freshwater ecology'], 'roles': [3, 8, 9]}, {'id': 20, 'key': 'advanced_research', 'name': 'Advanced Research', 'biome': 'industrial', 'cell': {'x': 174, 'z': 90}, 'color': '#758b99', 'resources': ['laboratory materials'], 'discoveries': ['experimental prototypes'], 'roles': [3, 5, 6]}, {'id': 21, 'key': 'rural_frontier', 'name': 'Rural Frontier', 'biome': 'farmland', 'cell': {'x': -162, 'z': 170}, 'color': '#9ca762', 'resources': ['fertile soil', 'crops'], 'discoveries': ['early settlement remains'], 'roles': [0, 2, 8]}, {'id': 22, 'key': 'coastal_communities', 'name': 'Coastal Communities', 'biome': 'coast', 'cell': {'x': -78, 'z': 170}, 'color': '#8ca497', 'resources': ['fish', 'salt'], 'discoveries': ['coastal history'], 'roles': [2, 5, 9, 11]}, {'id': 23, 'key': 'deep_ocean', 'name': 'Deep Ocean', 'biome': 'coast', 'cell': {'x': 6, 'z': 170}, 'color': '#316b84', 'resources': ['marine resources'], 'discoveries': ['deep-water surveys'], 'roles': [3, 9]}, {'id': 24, 'key': 'island_archipelago', 'name': 'Island Archipelago', 'biome': 'coast', 'cell': {'x': 90, 'z': 170}, 'color': '#7a9e8d', 'resources': ['fish', 'botanical samples'], 'discoveries': ['maritime archaeology'], 'roles': [3, 8, 9]}, {'id': 25, 'key': 'aerospace_range', 'name': 'Aerospace Test Range', 'biome': 'industrial', 'cell': {'x': 174, 'z': 170}, 'color': '#8c959f', 'resources': ['silica', 'metals'], 'discoveries': ['flight test results'], 'roles': [2, 3, 5, 6]}, {'id': 26, 'key': 'coral_reefs', 'name': 'Coral Reefs', 'biome': 'coast', 'cell': {'x': -162, 'z': 250}, 'color': '#478c8d', 'resources': ['reef fish'], 'discoveries': ['coral ecology'], 'roles': [3, 9]}, {'id': 27, 'key': 'tropical_islands', 'name': 'Tropical Islands', 'biome': 'coast', 'cell': {'x': -78, 'z': 250}, 'color': '#9eb888', 'resources': ['fruit and fish'], 'discoveries': ['island ecology'], 'roles': [2, 5, 9, 11]}, {'id': 28, 'key': 'open_ocean', 'name': 'Open Ocean', 'biome': 'coast', 'cell': {'x': 6, 'z': 250}, 'color': '#326e8b', 'resources': ['marine resources'], 'discoveries': ['ocean currents'], 'roles': [3, 9]}, {'id': 29, 'key': 'marine_sanctuary', 'name': 'Marine Sanctuary', 'biome': 'coast', 'cell': {'x': 90, 'z': 250}, 'color': '#3c8887', 'resources': ['protected habitat'], 'discoveries': ['marine biodiversity'], 'roles': [3, 9]}, {'id': 30, 'key': 'offshore_energy', 'name': 'Offshore Energy', 'biome': 'coast', 'cell': {'x': 174, 'z': 250}, 'color': '#5a8491', 'resources': ['wind energy'], 'discoveries': ['offshore engineering'], 'roles': [2, 5, 9, 11]}, {'id': 31, 'key': 'fishing_grounds', 'name': 'Fishing Grounds', 'biome': 'coast', 'cell': {'x': -162, 'z': 330}, 'color': '#4487a0', 'resources': ['fish'], 'discoveries': ['fishery surveys'], 'roles': [3, 9]}, {'id': 32, 'key': 'oceanic_trade_routes', 'name': 'Oceanic Trade Routes', 'biome': 'coast', 'cell': {'x': -78, 'z': 330}, 'color': '#386981', 'resources': ['cargo'], 'discoveries': ['navigation survey'], 'roles': [2, 5, 9, 11]}, {'id': 33, 'key': 'abyssal_trench', 'name': 'Abyssal Trench', 'biome': 'coast', 'cell': {'x': 6, 'z': 330}, 'color': '#264b70', 'resources': ['deep-water samples'], 'discoveries': ['depth survey'], 'roles': [3, 9]}, {'id': 34, 'key': 'underwater_research', 'name': 'Underwater Research', 'biome': 'coast', 'cell': {'x': 90, 'z': 330}, 'color': '#386e87', 'resources': ['scientific samples'], 'discoveries': ['marine research'], 'roles': [3, 9]}, {'id': 35, 'key': 'oceanic_frontier', 'name': 'Oceanic Frontier', 'biome': 'coast', 'cell': {'x': 174, 'z': 330}, 'color': '#32758b', 'resources': ['marine resources'], 'discoveries': ['frontier surveys'], 'roles': [3, 9]}, {'id': 36, 'key': 'lightcycle_stadium', 'name': 'Lightcycle Stadium', 'biome': 'industrial', 'cell': {'x': -246, 'z': -150}, 'color': '#566578', 'resources': ['spectator services', 'competition data'], 'discoveries': ['strategy and navigation trials'], 'roles': [2, 3, 5, 10, 11]}, {'id': 37, 'key': 'robotics_park', 'name': 'Robotics Engineering Park', 'biome': 'industrial', 'cell': {'x': -246, 'z': -70}, 'color': '#788b93', 'resources': ['robot components', 'engineering knowledge'], 'discoveries': ['grip and load trials'], 'roles': [2, 3, 5, 6]}, {'id': 38, 'key': 'science_district', 'name': 'Experimental Science District', 'biome': 'industrial', 'cell': {'x': -246, 'z': 10}, 'color': '#82969b', 'resources': ['laboratory supplies', 'knowledge'], 'discoveries': ['controlled experiments'], 'roles': [3, 4, 5, 6]}, {'id': 39, 'key': 'theme_parks', 'name': 'Theme Parks', 'biome': 'farmland', 'cell': {'x': -246, 'z': 90}, 'color': '#92a867', 'resources': ['hospitality', 'recreation'], 'discoveries': ['visitor activity'], 'roles': [2, 5, 8, 10, 11]}, {'id': 40, 'key': 'swamp', 'name': 'Swampland', 'biome': 'forest', 'cell': {'x': -246, 'z': 170}, 'color': '#526c47', 'resources': ['wetland plants', 'freshwater'], 'discoveries': ['wetland ecology'], 'roles': [0, 1, 3, 7, 9]}, {'id': 41, 'key': 'western_ocean', 'name': 'Western Ocean', 'biome': 'coast', 'cell': {'x': -246, 'z': 250}, 'color': '#286b82', 'resources': ['marine resources'], 'discoveries': ['navigation surveys'], 'roles': [3, 9, 11]}, {'id': 42, 'key': 'ocean_frontier_west', 'name': 'Ocean Frontier West', 'biome': 'coast', 'cell': {'x': -246, 'z': 330}, 'color': '#24566e', 'resources': ['marine resources'], 'discoveries': ['ocean ecology'], 'roles': [3, 9]}, {'id': 43, 'key': 'northern_airport', 'name': 'Northern Airport', 'biome': 'industrial', 'cell': {'x': 258, 'z': -150}, 'color': '#82949d', 'resources': ['air transport', 'cargo'], 'discoveries': ['flight navigation'], 'roles': [2, 5, 6, 11]}, {'id': 44, 'key': 'emergency_city', 'name': 'Emergency Response Training City', 'biome': 'industrial', 'cell': {'x': 258, 'z': -70}, 'color': '#8b827c', 'resources': ['medical supplies', 'response equipment'], 'discoveries': ['response and logistics trials'], 'roles': [2, 3, 4, 6, 10]}, {'id': 45, 'key': 'international_airport', 'name': 'International Airport', 'biome': 'industrial', 'cell': {'x': 258, 'z': 10}, 'color': '#82949d', 'resources': ['air transport', 'cargo'], 'discoveries': ['aviation logistics'], 'roles': [2, 3, 5, 6, 11]}, {'id': 46, 'key': 'rural_frontier_east', 'name': 'Rural Frontier East', 'biome': 'farmland', 'cell': {'x': 258, 'z': 90}, 'color': '#9bab73', 'resources': ['fertile soil', 'timber'], 'discoveries': ['settlement planning'], 'roles': [0, 1, 2, 8, 11]}, {'id': 47, 'key': 'coastal_airport', 'name': 'Coastal Airport', 'biome': 'industrial', 'cell': {'x': 258, 'z': 170}, 'color': '#879b9a', 'resources': ['air and sea cargo'], 'discoveries': ['intermodal transport'], 'roles': [2, 5, 6, 9, 11]}, {'id': 48, 'key': 'eastern_ocean', 'name': 'Eastern Ocean', 'biome': 'coast', 'cell': {'x': 258, 'z': 250}, 'color': '#286b82', 'resources': ['marine resources'], 'discoveries': ['navigation surveys'], 'roles': [3, 9, 11]}, {'id': 49, 'key': 'ocean_frontier_east', 'name': 'Ocean Frontier East', 'biome': 'coast', 'cell': {'x': 258, 'z': 330}, 'color': '#24566e', 'resources': ['marine resources'], 'discoveries': ['ocean ecology'], 'roles': [3, 9]}],
            "population_objective": 100, "population_objective_is_cap": False,
            "simulation_only": True, "execution_authority": False,
            "physical_action_authority": False}


def world_expansion_profile() -> Dict[str, Any]:
    """Read-only workstream index; acceptance remains in engineering checklist."""
    return {"schema": "SMWORLD_EXPANSION_V1",
            "workstreams": [{"id": key, "scope": scope, "status": status,
                             "full_acceptance": False}
                            for key, scope, status in _WORLD_EXPANSION_WORKSTREAMS],
            "active_population_ceiling": None, "population_objective": 100, "population_objective_is_cap": False, "earth_only_portals": True,
            "geography": world_geography_profile(),
            "experience": {"soundtrack_owner": "SarahMemoryMusicGenerator.MusicStudio",
                           "soundtrack_session_budget": 3, "soundtrack_requires_user_enable": True,
                           "wildlife_visual_cohort": 12, "synthetic_birds": 6, "synthetic_surface_fish": 8,
                           "local_quest_journal": "five_rotating_evidence_lanes",
                           "local_council": "three_advisory_offices_with_opt_in_tenure_checkpoint",
                           "individual_quests": "generation_bound_discovery_work_contact_chains",
                           "society_history": "bounded_observed_macro_and_individual_milestones",
                           "society_requirements": [82, 83, 84, 85, 105, 108, 120, 123, 124, 125, 126, 128, 130, 131, 144, 145, 149, 151, 152, 160],
                           "building_inspection": "one_furnished_ground_floor_cutaway_collision_retained", "wildlife_motion": "bounded_local_terrain_gait",
                           "weather_model": "synthetic_seeded_24_tick_fronts",
                           "water_model": "legacy_normalized_catchment_input_separate_from_local_weather",
                           "regional_excursions": "need_and_feedback_ranked_six_additional_local_facilities",
                           "regional_activity_receipts": "session_local_read_only_no_economic_mutation",
                           "soundtrack_playback": "cycle_generated_library_bounded_three_scores",
                           "computer": "bounded_custom_isa_assembly_memory_research_reports_and_sha256_replay",
                           "research_computer_max_jobs_per_active_second": 1,
                           "street_lights": "decorative_instanced_no_physical_authority",
                           "physical_validation": False},
            "execution_authority": False, "physical_action_authority": False}


def world_society_profile() -> Dict[str, Any]:
    """S24 local evidence contract. Existing civilization owns identities and funds."""
    return {
        "schema": "SMWORLD_SOCIETY_V1", "citizens": None, "history": 24,
        "max_encoded_chars": 2000000, "individual_quest_phases": 3,
        "scope": "local_simulation_evidence", "economic_mutation": False,
        "execution_authority": False, "physical_action_authority": False,
    }


def world_development_profile() -> Dict[str, Any]:
    """Return a detached, read-only display plan; no I/O, agents or execution."""
    classes = [
        {"id": code, "classification": name, "count": count}
        for code, name, count in _MATRIX_POPULATION
    ]
    return {
        "schema": "SARAHMEMORY_WORLD_DEVELOPMENT_PROFILE_V1",
        "population_target": sum(row["count"] for row in classes),
        "embodiments": classes,
        "population_status": "target_not_instantiated",
        "geography": world_geography_profile(),
        "autonomy": world_autonomy_profile(),
        "regional_infrastructure": world_regional_infrastructure_profile(),
        "citizen_memory": world_citizen_memory_profile(),
        "construction": world_construction_profile(),
        "environment": world_environment_profile(),
        "regional_facilities": {
            "schema": "SMWORLD_REGIONAL_FACILITIES_V1",
            "sites": [
                {"id": "timberworks", "cell": [-21, -15], "roles": [1, 7, 8]},
                {"id": "fishery", "cell": [-21, 30], "roles": [9]},
                {"id": "depot", "cell": [6, 30], "roles": [0, 8]},
                {"id": "industry", "cell": [24, 30], "roles": [2, 5, 6, 11]},
                {"id": "civic", "cell": [36, 10], "roles": [4, 10]},
                {"id": "observatory", "cell": [12, -15], "roles": [3]},
                {"id": "cryptology", "cell": [24, -15], "roles": [3]},
            ] + [{"id": "zone-" + z["key"], "cell": [z["cell"]["x"], z["cell"]["z"]],
                  "roles": z["roles"]} for z in world_geography_profile()["zones"] if z["id"] != 5],
            "receipt_limit": 48,
            "scope": "local_simulated_activity_observation",
            "economic_mutation": False,
            "execution_authority": False,
            "physical_action_authority": False,
        },
        "civic": {"schema": "SMWORLD_CIVIC_V1", "term_seconds": 60, "term_limit": 2, "history_limit": 48, "office_count": 3, "scope": "session_local_advisory", "economic_mutation": False, "execution_authority": False, "physical_action_authority": False},
        "quests": {"schema": "SMWORLD_QUESTS_V1", "active_limit": 5, "history_limit": 64, "actor_limit": None, "renew_seconds": 5, "scope": "session_local_simulation", "economic_mutation": False, "execution_authority": False, "physical_action_authority": False},
        "theme_world_integration": {
            "schema": "SMWORLD_THEME_INTEGRATION_V1", "policy": "theme_facility_representation",
            "execution_authority": False, "physical_action_authority": False,
            "hacktheplanet": {"stations": 9, "site": "cryptology", "scope": "closed_synthetic_lessons", "advance": "verified_only", "knowledge_owner": "local_theme_checkpoint", "synapse_promotion": False, "algorithm_count": 13, "next_assignment": "queued_or_random_after_verified", "eligible_retention": "sm_simulation_htp_integrity_v1", "retention_requires_explicit_consent": True},
            "matrix": {"site": "observatory", "scope": "synthetic_pattern_and_glyph_learning", "emergence": "read_only_glyph_projection", "eligible_retention": "sm_simulation_ocr_v1", "retention_requires_explicit_consent": True, "execution_authority": False},
            "pathfinder": {"scope": "local_simulated_flight", "space_seconds": 66, "world_seconds": 44, "network_organs": ["SarahMemoryNetwork", "SarahMemoryAPI", "SarahMemoryResearch", "SarahMemoryWebSYM", "appnet", "appnet2"], "network_authority": False, "synapse_promotion": False},
            "maintenance_leviathan": {"scope": "visual_diagnostic_observation", "virtual_tron_transfer": "explicit_nearby_citizen_only", "organs": ["SarahMemoryCleanup", "SarahMemoryCleanupDaily", "SarahMemoryAudit", "SarahMemoryDiagnostics", "SarahNetMCP_Diagnostics"], "ticket_closure_authority": False, "cleanup_authority": False, "execution_authority": False},
            "volcano": {"site": "volcano", "destination": "tron", "scope": "virtual_citizen_simulation", "automatic_rogue_detection": False, "random_virtual_drills": "explicit_session_opt_in", "agentx_first_chance": True, "dragon_miss_probability": 0.30, "miss_destination": "flytrap_perimeter", "real_agent_authority": False},
        },
        "visitor_policy": {"scope": "local_simulation_only", "max_world_ticks": 300,
                           "max_real_seconds": 600, "external_admission": False,
                           "external_code_execution": False, "world_data_export": False,
                           "resident_conversion": False, "required_review": ["AgentFirewall", "RoachMotel", "TrustRegistry", "SMUGCC"],
                           "execution_authority": False, "physical_action_authority": False},
        "society": world_society_profile(),
        "expansion": world_expansion_profile(),
        "hardware": {"schema": "SMWORLD_HARDWARE_V1", "source": "existing_local_self_body_view", "no_rescan": True},
        "navigation_evidence_baseline": evaluate_world_navigation_evidence(trials=0, successes=0),
        "agentx_population_assignment": "pending_owner_decision",
        "portal_policy": "earth_only_planned_not_implemented",
        "virtual_computer": {
            "schema": "SMWORLD_VIRTUAL_CPU_V1",
            "isa": "matrix_unsigned_word_v1",
            "word_bits": [8, 16, 32, 64],
            "guest_ram_bytes": {"8": 256, "16": 1024, "32": 4096, "64": 8192},
            "max_rom_bytes": 1024,
            "max_slice_instructions": 512,
            "max_session_instructions": 16384,
            "runtime": "local_ui_explicit_user_run_cooperative",
            "automatic_word_selection": "known_workload_bound_only",
            "adaptive_slice_ms": [0.5, 1.5],
            "running_program_word_width_immutable": True,
            "host_io": False,
            "execution_authority": False,
        },
        "execution_authority": False,
        "physical_action_authority": False,
    }


# ---------------------------------------------------------------------------
# Enums and bounded classifications
# ---------------------------------------------------------------------------

class WorldObjectKind(str, Enum):
    REAL = "real"                  # Direct physical-world counterpart exists.
    DIGITAL_TWIN = "digital_twin"  # Represents a real object but is not authority over it.
    VIRTUAL = "virtual"            # Digital-native persistent object.
    SIMULATED = "simulated"        # Counterfactual/scenario object.


class EpistemicState(str, Enum):
    OBSERVED = "observed"
    VERIFIED = "verified"
    INFERRED = "inferred"
    SIMULATED = "simulated"
    UNKNOWN = "unknown"


class EntityType(str, Enum):
    WORLD = "world"
    REGION = "region"
    SITE = "site"
    STRUCTURE = "structure"
    ROOM = "room"
    MACHINE = "machine"
    DEVICE = "device"
    SENSOR = "sensor"
    HUMAN = "human"
    AI_ENTITY = "ai_entity"
    AVATAR = "avatar"
    MODEL_RESOURCE = "model_resource"
    DATA_CENTER = "data_center"
    STORAGE = "storage"
    COMPUTE_NODE = "compute_node"
    ASSET = "asset"
    DOCUMENT = "document"
    EVENT = "event"
    UNKNOWN = "unknown"


class AuthorityBoundary(str, Enum):
    DISPLAY_ONLY = "display_only"
    READ_RETURN_ONLY = "read_return_only"
    SIMULATION_ONLY = "simulation_only"
    USER_APPROVAL_REQUIRED = "user_approval_required"
    PHYSICAL_ACTION_FORBIDDEN = "physical_action_forbidden"


class WorldEventKind(str, Enum):
    OBSERVATION = "observation"
    COGNITIVE_RECEIPT = "cognitive_receipt"
    ENTITY_CREATED = "entity_created"
    ENTITY_UPDATED = "entity_updated"
    RELATIONSHIP_UPDATED = "relationship_updated"
    XR_PACKET_BUILT = "xr_packet_built"
    AVATAR_PACKET_BUILT = "avatar_packet_built"
    SCENARIO_FORK = "scenario_fork"
    POLICY_DENIED = "policy_denied"
    ERROR = "error"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class Vec3:
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    frame: str = "local"


@dataclass
class GeoPose:
    lat: Optional[float] = None
    lon: Optional[float] = None
    alt_m: Optional[float] = None
    heading_deg: Optional[float] = None
    frame: str = "wgs84"


@dataclass
class Provenance:
    source: str = "unknown"
    source_kind: str = "unknown"
    observed_at: float = field(default_factory=time.time)
    confidence: float = 0.0
    evidence_hash: str = ""
    notes: str = ""


@dataclass
class WorldRelationship:
    subject_id: str
    predicate: str
    object_id: str
    confidence: float = 0.50
    provenance: Provenance = field(default_factory=Provenance)
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class WorldEntity:
    entity_id: str
    name: str
    entity_type: EntityType = EntityType.UNKNOWN
    object_kind: WorldObjectKind = WorldObjectKind.VIRTUAL
    epistemic_state: EpistemicState = EpistemicState.UNKNOWN
    local_position: Vec3 = field(default_factory=Vec3)
    geo_pose: Optional[GeoPose] = None
    authority_boundary: AuthorityBoundary = AuthorityBoundary.DISPLAY_ONLY
    properties: Dict[str, Any] = field(default_factory=dict)
    relationships: List[WorldRelationship] = field(default_factory=list)
    provenance: Provenance = field(default_factory=Provenance)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    revision: int = 0

    def update(self, **fields: Any) -> None:
        """Display state may change; verified status and authority cannot self-elevate."""
        protected={'entity_id','authority_boundary','epistemic_state','provenance','created_at','revision'}
        for key,value in fields.items():
            if key not in protected and hasattr(self,key):
                setattr(self,key,value)
        self.revision+=1
        self.updated_at=time.time()


@dataclass
class WorldEvent:
    event_id: str
    kind: WorldEventKind
    subject_id: str = ""
    summary: str = ""
    payload: Dict[str, Any] = field(default_factory=dict)
    authority_boundary: AuthorityBoundary = AuthorityBoundary.DISPLAY_ONLY
    timestamp: float = field(default_factory=time.time)
    event_hash: str = ""

    def seal(self) -> "WorldEvent":
        material = json.dumps(
            {
                "event_id": self.event_id,
                "kind": self.kind.value,
                "subject_id": self.subject_id,
                "summary": self.summary,
                "payload": self.payload,
                "authority_boundary": self.authority_boundary.value,
                "timestamp": self.timestamp,
            },
            sort_keys=True,
            default=str,
        ).encode("utf-8")
        self.event_hash = hashlib.sha256(material).hexdigest()
        return self


@dataclass
class WorldSnapshot:
    schema: str = WORLD_SCHEMA
    world_id: str = "sarahmemory.world.root"
    generated_at: float = field(default_factory=time.time)
    entity_count: int = 0
    relationship_count: int = 0
    entities: List[Dict[str, Any]] = field(default_factory=list)
    execution_authority: bool = False
    physical_action_authority: bool = False


@dataclass
class WorldRequest:
    capability: str
    payload: Any
    requester_id: str = "sarah"
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    context: Dict[str, Any] = field(default_factory=dict)
    max_resources: int = 3
    require_consensus: bool = False


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def _safe_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, default=str, ensure_ascii=False)


def _sha256_obj(obj: Any) -> str:
    return hashlib.sha256(_safe_json(obj).encode("utf-8")).hexdigest()


def _base_dir() -> Path:
    try:
        import SarahMemoryGlobals as config  # type: ignore
        base = getattr(config, "BASE_DIR", None)
        if base:
            return Path(str(base)).expanduser().resolve()
    except Exception:
        pass
    here = Path(__file__).resolve()
    if here.parent.name.lower() == "core":
        return here.parent.parent.resolve()
    for parent in here.parents:
        if (parent / "core").is_dir() and ((parent / "data").is_dir() or (parent / "resources").is_dir()):
            return parent.resolve()
    return Path.cwd().resolve()


def _data_dir() -> Path:
    try:
        import SarahMemoryGlobals as config  # type: ignore
        data = getattr(config, "DATA_DIR", None)
        if data:
            return Path(str(data)).expanduser().resolve()
    except Exception:
        pass
    return (_base_dir() / "data").resolve()


def _world_dir() -> Path:
    path = _data_dir() / "world_matrix"
    path.mkdir(parents=True, exist_ok=True)
    return path


# ---------------------------------------------------------------------------
# Lightweight ledger/state store
# ---------------------------------------------------------------------------

class WorldLedger:
    """Append-only local draft ledger for world events.

    This is not a replacement for the authoritative SarahMemory ledger. It is a
    draft local event journal so the world layer can be tested without mutating
    other modules.
    """

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path or (_world_dir() / "world_events.jsonl")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def append(self, event: WorldEvent) -> WorldEvent:
        event.seal()
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(_safe_json(asdict(event)) + "\n")
        return event


class WorldStateStore:
    """In-memory world state with optional JSON persistence."""

    # A bound on serialized bytes protects load from accidental/untrusted huge JSON,
    # not a citizen cap (the browser civilization owns its own checkpoint).
    _MAX_STATE_BYTES = 64 * 1024 * 1024

    def __init__(self, state_path: Optional[Path] = None, ledger: Optional[WorldLedger] = None) -> None:
        self.state_path = state_path or (_world_dir() / "world_state.json")
        self.ledger = ledger or WorldLedger()
        self.entities: Dict[str, WorldEntity] = {}
        self.relationships: List[WorldRelationship] = []
        self._lock = threading.RLock()

    def add_entity(self, entity: WorldEntity) -> WorldEntity:
        with self._lock:
            if not entity.entity_id:
                entity.entity_id = f"entity.{uuid.uuid4()}"
            if entity.entity_id in self.entities:
                raise ValueError("Entity already registered; use upsert_entity")
            if entity.relationships:
                raise ValueError("Register relationships via add_relationship")
            candidate = copy.deepcopy(entity)
            candidate.updated_at = time.time()
            candidate.revision += 1
            self.ledger.append(WorldEvent(
                event_id=str(uuid.uuid4()), kind=WorldEventKind.ENTITY_CREATED,
                subject_id=candidate.entity_id, summary=f"Entity registered: {candidate.name}",
                payload={"entity": asdict(candidate)}, authority_boundary=candidate.authority_boundary,
            ))
            entity.updated_at = candidate.updated_at
            entity.revision = candidate.revision
            self.entities[entity.entity_id] = entity
            return entity

    def upsert_entity(self, entity: WorldEntity) -> WorldEntity:
        with self._lock:
            current = self.entities.get(entity.entity_id)
            if current is None:
                return self.add_entity(entity)
            candidate = copy.deepcopy(current)
            candidate.update(
                name=entity.name, entity_type=entity.entity_type, object_kind=entity.object_kind,
                epistemic_state=entity.epistemic_state, local_position=copy.deepcopy(entity.local_position),
                geo_pose=copy.deepcopy(entity.geo_pose), authority_boundary=entity.authority_boundary,
                properties=copy.deepcopy(entity.properties), provenance=entity.provenance,
            )
            self.ledger.append(WorldEvent(
                event_id=str(uuid.uuid4()), kind=WorldEventKind.ENTITY_UPDATED,
                subject_id=candidate.entity_id, summary=f"Entity updated: {candidate.name}",
                payload={"entity": asdict(candidate)}, authority_boundary=candidate.authority_boundary,
            ))
            # Preserve existing object identity and relationship list for readers.
            current.update(name=candidate.name, entity_type=candidate.entity_type,
                           object_kind=candidate.object_kind, local_position=candidate.local_position,
                           geo_pose=candidate.geo_pose, properties=candidate.properties)
            current.updated_at = candidate.updated_at
            return current

    def get(self, entity_id: str) -> Optional[WorldEntity]:
        with self._lock:
            return self.entities.get(entity_id)

    def add_relationship(self, relationship: WorldRelationship) -> WorldRelationship:
        with self._lock:
            if relationship.subject_id not in self.entities or relationship.object_id not in self.entities:
                raise ValueError("Both relationship endpoints must be registered")
            if not relationship.predicate or not math.isfinite(relationship.confidence) or not 0 <= relationship.confidence <= 1:
                raise ValueError("Invalid relationship")
            key = (relationship.subject_id, relationship.predicate, relationship.object_id)
            for existing in self.relationships:
                if (existing.subject_id, existing.predicate, existing.object_id) == key:
                    return existing
            candidate = copy.deepcopy(relationship)
            self.ledger.append(WorldEvent(
                event_id=str(uuid.uuid4()), kind=WorldEventKind.RELATIONSHIP_UPDATED,
                subject_id=candidate.subject_id,
                summary=f"Relationship: {candidate.subject_id} {candidate.predicate} {candidate.object_id}",
                payload={"relationship": asdict(candidate)}, authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
            ))
            self.relationships.append(candidate)
            subject = self.entities[candidate.subject_id]
            subject.relationships.append(candidate)
            subject.updated_at = time.time()
            subject.revision += 1
            return candidate

    def snapshot(self, limit: int = 250) -> WorldSnapshot:
        from itertools import islice
        with self._lock:
            entities = [asdict(e) for e in islice(self.entities.values(), max(1, limit))]
            return WorldSnapshot(entity_count=len(self.entities), relationship_count=len(self.relationships), entities=entities)

    def save(self) -> None:
        with self._lock:
            # Serialize all entities; the presentation snapshot limit is not a persistence limit.
            material = asdict(WorldSnapshot(entity_count=len(self.entities),
                                            relationship_count=len(self.relationships),
                                            entities=[asdict(e) for e in self.entities.values()]))
            raw = json.dumps(material, sort_keys=True, default=str, ensure_ascii=False, allow_nan=False).encode("utf-8")
            if len(raw) > self._MAX_STATE_BYTES:
                raise ValueError("World checkpoint byte budget exceeded; prior checkpoint preserved")
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            temp_path = None
            try:
                with tempfile.NamedTemporaryFile(mode="wb", dir=self.state_path.parent,
                                                 prefix=self.state_path.name + ".", suffix=".tmp", delete=False) as out:
                    temp_path = Path(out.name)
                    out.write(raw)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temp_path, self.state_path)
            finally:
                if temp_path is not None:
                    temp_path.unlink(missing_ok=True)

    def load(self) -> None:
        with self._lock:
            if not self.state_path.exists():
                return
            # Parse and verify everything before replacing any live state.
            with self.state_path.open("rb") as f:
                raw = f.read(self._MAX_STATE_BYTES + 1)
            if len(raw) > self._MAX_STATE_BYTES:
                raise ValueError("World checkpoint byte budget exceeded")
            def reject_nonfinite(value):
                raise ValueError("Nonfinite world checkpoint value: " + value)
            obj = json.loads(raw, parse_constant=reject_nonfinite)
            if (not isinstance(obj, dict) or obj.get("schema") != WORLD_SCHEMA
                    or obj.get("execution_authority") is not False or obj.get("physical_action_authority") is not False
                    or not isinstance(obj.get("entities"), list)
                    or type(obj.get("entity_count")) is not int or obj["entity_count"] != len(obj["entities"])
                    or type(obj.get("relationship_count")) is not int):
                raise ValueError("Invalid world checkpoint structure")
            entities: Dict[str, WorldEntity] = {}
            relationships: List[WorldRelationship] = []
            keys = set()
            for row in obj["entities"]:
                if not isinstance(row, dict) or not isinstance(row.get("entity_id"), str) or not row["entity_id"] or row["entity_id"] in entities:
                    raise ValueError("Missing or duplicate world identity")
                entity = self._entity_from_dict(row)
                if not all(type(n) in (int, float) and math.isfinite(n) for n in
                           (entity.local_position.x, entity.local_position.y, entity.local_position.z,
                            entity.created_at, entity.updated_at)) or entity.revision < 0:
                    raise ValueError("Invalid entity position or revision")
                for rel in entity.relationships:
                    key = (rel.subject_id, rel.predicate, rel.object_id)
                    if rel.subject_id != entity.entity_id or not rel.predicate or not rel.object_id or key in keys or not 0 <= rel.confidence <= 1:
                        raise ValueError("Invalid or duplicate world relationship")
                    keys.add(key)
                    relationships.append(rel)
                entities[entity.entity_id] = entity
            if len(relationships) != obj["relationship_count"] or any(r.object_id not in entities for r in relationships):
                raise ValueError("World relationship count or endpoint mismatch")
            self.entities = entities
            self.relationships = relationships

    @staticmethod
    def _entity_from_dict(raw: Dict[str, Any]) -> WorldEntity:
        local = raw.get("local_position") or {}
        geo = raw.get("geo_pose")
        prov = raw.get("provenance") or {}
        rels = []
        for r in raw.get("relationships") or []:
            rp = r.get("provenance") or {}
            rels.append(WorldRelationship(
                subject_id=str(r.get("subject_id") or ""),
                predicate=str(r.get("predicate") or ""),
                object_id=str(r.get("object_id") or ""),
                confidence=float(r.get("confidence") or 0.0),
                provenance=Provenance(**{k: rp.get(k) for k in Provenance.__dataclass_fields__.keys() if k in rp}),
                metadata=dict(r.get("metadata") or {}),
            ))
        return WorldEntity(
            entity_id=str(raw.get("entity_id") or f"entity.{uuid.uuid4()}"),
            name=str(raw.get("name") or "Unnamed Entity"),
            entity_type=EntityType(str(raw.get("entity_type") or EntityType.UNKNOWN.value)),
            object_kind=WorldObjectKind(str(raw.get("object_kind") or WorldObjectKind.VIRTUAL.value)),
            epistemic_state=EpistemicState.UNKNOWN,  # local JSON has no authenticated verification receipt
            local_position=Vec3(**{k: local.get(k) for k in Vec3.__dataclass_fields__.keys() if k in local}),
            geo_pose=GeoPose(**{k: geo.get(k) for k in GeoPose.__dataclass_fields__.keys() if k in geo}) if isinstance(geo, dict) else None,
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,  # saved state never conveys authority
            properties=dict(raw.get("properties") or {}),
            relationships=rels,
            provenance=Provenance(**{k: prov.get(k) for k in Provenance.__dataclass_fields__.keys() if k in prov}),
            created_at=float(raw.get("created_at") or time.time()),
            updated_at=float(raw.get("updated_at") or time.time()),
            revision=int(raw.get("revision") or 0),
        )


# ---------------------------------------------------------------------------
# AgentFirewall / SMUGCC bridge
# ---------------------------------------------------------------------------

class AgentFirewallBridge:
    """Optional bridge into SarahMemoryAgentFirewall.

    If the authoritative module is not importable in the current test folder, the
    bridge fails closed for external surfaces and only allows local/display-only
    internal packets.
    """

    def __init__(self) -> None:
        self.module = None
        try:
            self.module = importlib.import_module("SarahMemoryAgentFirewall")
        except Exception:
            self.module = None

    def build_smugcc_envelope(self, *, provider: str, source_protocol: str, capability: str, payload: Any) -> Dict[str, Any]:
        payload_hash = _sha256_obj(payload)
        return {
            "schema": "SarahMemory.SMUGCC.envelope.draft.v1",
            "identity": {
                "origin": "external" if provider not in {"local", "sarahmemory"} else "local",
                "provider": provider,
                "subject_id": f"capability::{capability}",
            },
            "protocol": {
                "source_protocol": source_protocol,
                "payload_hash": payload_hash,
            },
            "authority": {
                "requested": ["read_return_only"],
                "forbidden": ["shell", "filesystem", "device", "memory", "execute", "admin", "physical_action"],
            },
            "governance": {
                "safety_policy_required": True,
                "security_governor_required": True,
                "assurance_required": True,
                "operatorcore_required": True,
                "ledger_required": True,
            },
            "passport": {
                "required": provider not in {"local", "sarahmemory"},
                "scope": "cognitive.external.read_return_only",
            },
            "payload": {
                "capability": capability,
                "digest": payload_hash,
            },
            "execution_authority": False,
        }

    def inspect_external_cognitive_surface(self, envelope: Dict[str, Any]) -> Dict[str, Any]:
        if self.module is not None and hasattr(self.module, "guard_smugcc_external_boundary"):
            try:
                return self.module.guard_smugcc_external_boundary(envelope, source=MODULE_NAME, remote_addr="sarahnet-world")
            except Exception as exc:
                return {
                    "ok": False,
                    "verdict": "DENY",
                    "reason": f"agent_firewall_exception:{type(exc).__name__}",
                    "execution_authority": False,
                }
        # Safe fallback: local is allowed; external requires authoritative firewall.
        identity = envelope.get("identity") if isinstance(envelope.get("identity"), dict) else {}
        origin = str(identity.get("origin") or "").lower()
        if origin == "local":
            return {"ok": True, "verdict": "ALLOW", "reason": "fallback_local_display_only", "execution_authority": False}
        return {
            "ok": False,
            "verdict": "REQUIRE_AUTHORITATIVE_AGENT_FIREWALL",
            "reason": "SarahMemoryAgentFirewall_not_importable_in_draft_context",
            "execution_authority": False,
        }


# ---------------------------------------------------------------------------
# Cognitive fabric bridge
# ---------------------------------------------------------------------------

class CognitiveFabricBridge:
    """Adapter into SarahMemoryCognitiveSNFabric when present.

    This bridge is intentionally conservative. It can run local/deterministic
    fabric demos but treats public web resources as unavailable unless the real
    SarahMemory browser executor and policy path are wired separately.
    """

    def __init__(self, firewall: Optional[AgentFirewallBridge] = None) -> None:
        self.firewall = firewall or AgentFirewallBridge()
        self.module = None
        self.fabric = None
        try:
            self.module = importlib.import_module("SarahMemoryCognitiveSNFabric")
        except Exception:
            self.module = None
        if self.module is not None and hasattr(self.module, "build_demo_fabric"):
            try:
                self.fabric = self.module.build_demo_fabric()
            except Exception:
                self.fabric = None

    def execute(self, request: WorldRequest) -> Dict[str, Any]:
        envelope = self.firewall.build_smugcc_envelope(
            provider="sarahmemory",
            source_protocol="local_world_matrix",
            capability=request.capability,
            payload=request.payload,
        )
        verdict = self.firewall.inspect_external_cognitive_surface(envelope)
        if not verdict.get("ok") and str(verdict.get("verdict")) not in {"ALLOW", "REQUIRE_TRUSTREGISTRY_PASSPORT"}:
            return {
                "ok": False,
                "status": "denied",
                "reason": verdict.get("reason", "policy_denied"),
                "firewall": verdict,
                "execution_authority": False,
            }

        if self.fabric is None or self.module is None:
            return {
                "ok": False,
                "status": "unavailable",
                "reason": "SarahMemoryCognitiveSNFabric_not_available_or_not_wired",
                "firewall": verdict,
                "execution_authority": False,
            }

        try:
            cognitive_request = self.module.CognitiveRequest(
                capability=request.capability,
                payload=request.payload,
                requester_id=request.requester_id,
                request_id=request.request_id,
                context=request.context,
                require_consensus=request.require_consensus,
                max_resources=request.max_resources,
            )
            receipt = self.fabric.execute(cognitive_request)
            return {
                "ok": bool(getattr(receipt, "fused_output", None) is not None),
                "status": "ok",
                "receipt": asdict(receipt),
                "firewall": verdict,
                "execution_authority": False,
            }
        except Exception as exc:
            return {
                "ok": False,
                "status": "failed",
                "reason": f"cognitive_fabric_exception:{type(exc).__name__}:{exc}",
                "firewall": verdict,
                "execution_authority": False,
            }


# ---------------------------------------------------------------------------
# XR / Avatar display packet builder
# ---------------------------------------------------------------------------

class WorldDisplayBridge:
    """Converts semantic world state into display packets.

    These packets are read-only visualization contracts. They are suitable for
    AvatarPanel/VRHudRenderer consumption but carry no execution authority.
    """

    def __init__(self, store: WorldStateStore) -> None:
        self.store = store

    @staticmethod
    def _entity_to_target(entity: WorldEntity, idx: int = 0) -> Dict[str, Any]:
        # Screen-space bbox is optional. Default creates a stable diagnostic box
        # rather than pretending to know real camera coordinates.
        seed = int(hashlib.sha256(entity.entity_id.encode("utf-8")).hexdigest()[:8], 16)
        x = 0.10 + ((seed % 70) / 100.0)
        y = 0.15 + (((seed // 7) % 60) / 100.0)
        w = 0.12
        h = 0.10
        return {
            "id": entity.entity_id,
            "label": entity.name,
            "class": entity.entity_type.value,
            "confidence": float(entity.provenance.confidence or 0.50),
            "bbox": [max(0.0, x), max(0.0, y), min(1.0, x + w), min(1.0, y + h)],
            "vectors": {
                "dx": entity.local_position.x,
                "dy": entity.local_position.y,
                "dz_est": entity.local_position.z,
            },
            "world": {
                "object_kind": entity.object_kind.value,
                "epistemic_state": entity.epistemic_state.value,
                "authority_boundary": entity.authority_boundary.value,
            },
        }

    def build_world_packet(self, *, observer_id: str = "sarah", limit: int = 32) -> Dict[str, Any]:
        entities = list(self.store.entities.values())[: max(1, limit)]
        return {
            "ok": True,
            "schema": WORLD_PACKET_SCHEMA,
            "observer_id": observer_id,
            "generated_at": time.time(),
            "world_id": "sarahmemory.world.root",
            "entity_count": len(self.store.entities),
            "relationship_count": len(self.store.relationships),
            "entities": [asdict(e) for e in entities],
            "execution_authority": False,
            "physical_action_authority": False,
        }

    def build_hud_packet(self, *, observer_id: str = "sarah", limit: int = 16) -> Dict[str, Any]:
        entities = list(self.store.entities.values())[: max(1, limit)]
        packet = {
            "schema": HUD_PACKET_SCHEMA,
            "source": MODULE_NAME,
            "world_packet_schema": WORLD_PACKET_SCHEMA,
            "mode": "WORLD_MATRIX_OBSERVE_ONLY",
            "frame": {
                "frame_id": f"world-{int(time.time() * 1000)}",
                "source": "SarahMemoryWorldMatrixFabric",
                "width": 1920,
                "height": 1080,
            },
            "active_targets": [self._entity_to_target(e, i) for i, e in enumerate(entities)],
            "compute_integrity": {
                "thread_state": {"active_threads": 0},
                "memory_pool_mb": "draft",
                "world_entities": len(self.store.entities),
                "world_relationships": len(self.store.relationships),
            },
            "kinetic_integrity": {
                "body_state": "OBSERVE_ONLY",
                "movement_lock": True,
                "devices": [],
            },
            "smget_state": {
                "state": "NO_ACTIVE_ACTION_CONTRACT",
                "decision": "READ_ONLY_WITNESS",
                "rollback_ready": True,
            },
            "authority": {
                "execution_authority": False,
                "physical_action_authority": False,
                "movement_locked": True,
                "user_final_authority": True,
            },
            "generated_at": time.time(),
        }
        self.store.ledger.append(WorldEvent(
            event_id=str(uuid.uuid4()),
            kind=WorldEventKind.XR_PACKET_BUILT,
            subject_id=observer_id,
            summary="Built read-only SMHUD world packet",
            payload={"target_count": len(packet["active_targets"]), "schema": HUD_PACKET_SCHEMA},
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
        ))
        return packet

    def build_avatar_panel_packet(self, *, observer_id: str = "sarah", mode: str = "WORLD_VIEW", limit: int = 64) -> Dict[str, Any]:
        entities = list(self.store.entities.values())[: max(1, limit)]
        packet = {
            "ok": True,
            "schema": AVATAR_PANEL_WORLD_PACKET_SCHEMA,
            "source": MODULE_NAME,
            "observer_id": observer_id,
            "suggested_panel_mode": mode,
            "world_id": "sarahmemory.world.root",
            "scene": {
                "title": "SarahMemory World Matrix",
                "entity_count": len(self.store.entities),
                "relationship_count": len(self.store.relationships),
                "entities": [asdict(e) for e in entities],
            },
            "avatar_state_overlay": {
                "attention": "world_matrix",
                "thinking": False,
                "listening": False,
                "speaking": False,
            },
            "controls": {
                "can_execute_actions": False,
                "can_authorize_movement": False,
                "can_control_devices": False,
                "read_only": True,
            },
            "authority": {
                "execution_authority": False,
                "physical_action_authority": False,
                "user_final_authority": True,
            },
            "generated_at": time.time(),
        }
        self.store.ledger.append(WorldEvent(
            event_id=str(uuid.uuid4()),
            kind=WorldEventKind.AVATAR_PACKET_BUILT,
            subject_id=observer_id,
            summary="Built AvatarPanel world packet",
            payload={"entity_count": len(entities), "schema": AVATAR_PANEL_WORLD_PACKET_SCHEMA},
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
        ))
        return packet


# ---------------------------------------------------------------------------
# Main integration organ
# ---------------------------------------------------------------------------

class SarahMemoryWorldMatrixFabric:
    """Draft integration organ for SarahMemory World / SarahNet / XR."""

    def __init__(
        self,
        store: Optional[WorldStateStore] = None,
        firewall: Optional[AgentFirewallBridge] = None,
        cognitive: Optional[CognitiveFabricBridge] = None,
    ) -> None:
        self.store = store or WorldStateStore()
        self.firewall = firewall or AgentFirewallBridge()
        self.cognitive = cognitive or CognitiveFabricBridge(self.firewall)
        self.display = WorldDisplayBridge(self.store)

    def boot_seed_world(self) -> Dict[str, Any]:
        """Create minimal root entities for a useful first visualization."""
        root = self.store.upsert_entity(WorldEntity(
            entity_id="world.sarahmemory.root",
            name="SarahMemory World Root",
            entity_type=EntityType.WORLD,
            object_kind=WorldObjectKind.VIRTUAL,
            epistemic_state=EpistemicState.VERIFIED,
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
            provenance=Provenance(source=MODULE_NAME, source_kind="system_seed", confidence=1.0),
            properties={
                "description": "Persistent governed semantic world substrate.",
                "rendering_role": "world_root",
            },
        ))
        sarah = self.store.upsert_entity(WorldEntity(
            entity_id="ai.sarah.primary",
            name="Sarah",
            entity_type=EntityType.AI_ENTITY,
            object_kind=WorldObjectKind.VIRTUAL,
            epistemic_state=EpistemicState.VERIFIED,
            authority_boundary=AuthorityBoundary.READ_RETURN_ONLY,
            local_position=Vec3(0.0, 0.0, 0.0, "world_root"),
            provenance=Provenance(source=MODULE_NAME, source_kind="system_seed", confidence=1.0),
            properties={
                "role": "governed_identity",
                "external_models_are_organs": True,
                "execution_authority": False,
            },
        ))
        panel = self.store.upsert_entity(WorldEntity(
            entity_id="surface.avatar_panel.primary",
            name="Avatar Panel Portal",
            entity_type=EntityType.DEVICE,
            object_kind=WorldObjectKind.DIGITAL_TWIN,
            epistemic_state=EpistemicState.VERIFIED,
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
            local_position=Vec3(1.0, 0.0, 0.0, "world_root"),
            provenance=Provenance(source=MODULE_NAME, source_kind="system_seed", confidence=1.0),
            properties={
                "surface": "AvatarPanel",
                "modes": ["AVATAR_2D", "AVATAR_3D", "WORLD_VIEW", "XR_VIEW"],
                "read_only": True,
            },
        ))
        hud = self.store.upsert_entity(WorldEntity(
            entity_id="surface.vr_hud.primary",
            name="VR Operator HUD",
            entity_type=EntityType.DEVICE,
            object_kind=WorldObjectKind.DIGITAL_TWIN,
            epistemic_state=EpistemicState.VERIFIED,
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
            local_position=Vec3(-1.0, 0.0, 0.0, "world_root"),
            provenance=Provenance(source=MODULE_NAME, source_kind="system_seed", confidence=1.0),
            properties={
                "surface": "VRHudRenderer",
                "mode": "OBSERVE_ONLY",
                "read_only": True,
            },
        ))
        # Boot seeding is repeatable: retain one root membership edge per target.
        existing = {(r.subject_id, r.predicate, r.object_id) for r in self.store.relationships}
        for member in (sarah, panel, hud):
            if (root.entity_id, "contains", member.entity_id) not in existing:
                self.store.add_relationship(WorldRelationship(root.entity_id, "contains", member.entity_id, 1.0))
        self.store.save()
        return asdict(self.store.snapshot())

    def submit_observation(
        self,
        *,
        entity_id: str,
        name: str,
        entity_type: EntityType = EntityType.UNKNOWN,
        object_kind: WorldObjectKind = WorldObjectKind.DIGITAL_TWIN,
        epistemic_state: EpistemicState = EpistemicState.OBSERVED,
        source: str = "unknown",
        confidence: float = 0.50,
        properties: Optional[Dict[str, Any]] = None,
    ) -> WorldEntity:
        entity = WorldEntity(
            entity_id=entity_id,
            name=name,
            entity_type=entity_type,
            object_kind=object_kind,
            epistemic_state=EpistemicState.OBSERVED,  # unverified observations may not self-certify
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
            provenance=Provenance(source=source, source_kind="observation", confidence=max(0.0, min(1.0, confidence))),
            properties=properties or {},
        )
        out = self.store.upsert_entity(entity)
        self.store.ledger.append(WorldEvent(
            event_id=str(uuid.uuid4()),
            kind=WorldEventKind.OBSERVATION,
            subject_id=out.entity_id,
            summary=f"Observation submitted: {out.name}",
            payload={"entity": asdict(out)},
            authority_boundary=AuthorityBoundary.DISPLAY_ONLY,
        ))
        self.store.save()
        return out

    def run_cognitive_request(self, request: WorldRequest) -> Dict[str, Any]:
        result = self.cognitive.execute(request)
        self.store.ledger.append(WorldEvent(
            event_id=str(uuid.uuid4()),
            kind=WorldEventKind.COGNITIVE_RECEIPT if result.get("ok") else WorldEventKind.POLICY_DENIED,
            subject_id=request.request_id,
            summary=f"Cognitive request {result.get('status')}: {request.capability}",
            payload=result,
            authority_boundary=AuthorityBoundary.READ_RETURN_ONLY,
        ))
        return result

    def fork_scenario(self, scenario_name: str, assumption_delta: Dict[str, Any]) -> Dict[str, Any]:
        scenario_id = f"scenario.{uuid.uuid4()}"
        base_hash = _sha256_obj(asdict(self.store.snapshot(limit=1000000)))
        event = WorldEvent(
            event_id=str(uuid.uuid4()),
            kind=WorldEventKind.SCENARIO_FORK,
            subject_id=scenario_id,
            summary=f"Scenario fork created: {scenario_name}",
            payload={
                "scenario_id": scenario_id,
                "scenario_name": scenario_name,
                "base_world_hash": base_hash,
                "assumption_delta": assumption_delta,
                "simulation_only": True,
            },
            authority_boundary=AuthorityBoundary.SIMULATION_ONLY,
        )
        self.store.ledger.append(event)
        return {
            "ok": True,
            "schema": "SARAHMEMORY_WORLD_SCENARIO_FORK_V1",
            "scenario_id": scenario_id,
            "scenario_name": scenario_name,
            "base_world_hash": base_hash,
            "assumption_delta": assumption_delta,
            "execution_authority": False,
            "physical_action_authority": False,
        }

    def build_packets(self) -> Dict[str, Any]:
        return {
            "ok": True,
            "world": self.display.build_world_packet(),
            "avatar_panel": self.display.build_avatar_panel_packet(),
            "vr_hud": self.display.build_hud_packet(),
            "execution_authority": False,
            "physical_action_authority": False,
        }


# ---------------------------------------------------------------------------
# Smoke test
# ---------------------------------------------------------------------------

def build_demo_world() -> SarahMemoryWorldMatrixFabric:
    world = SarahMemoryWorldMatrixFabric()
    world.boot_seed_world()
    world.submit_observation(
        entity_id="resource.local.reasoner",
        name="Local Reasoner Capability",
        entity_type=EntityType.MODEL_RESOURCE,
        object_kind=WorldObjectKind.VIRTUAL,
        epistemic_state=EpistemicState.VERIFIED,
        source=MODULE_NAME,
        confidence=0.95,
        properties={
            "capability": "reason.compare",
            "access_mode": "local",
            "authority": "read_return_only",
        },
    )
    world.submit_observation(
        entity_id="surface.public_web_model.placeholder",
        name="Public Web Model Placeholder",
        entity_type=EntityType.MODEL_RESOURCE,
        object_kind=WorldObjectKind.VIRTUAL,
        epistemic_state=EpistemicState.UNKNOWN,
        source=MODULE_NAME,
        confidence=0.25,
        properties={
            "capability": "unknown",
            "access_mode": "public_web_ui",
            "automation_permitted": None,
            "blocked_until_policy_verified": True,
        },
    )
    return world


def _smoke_test() -> None:
    world = build_demo_world()
    cognitive = world.run_cognitive_request(WorldRequest(
        capability="reason.compare",
        payload="SarahMemory World Matrix smoke test",
        requester_id="sarah",
        require_consensus=True,
        max_resources=2,
    ))
    packets = world.build_packets()
    scenario = world.fork_scenario("demo_counterfactual", {"assumption": "resource.local.reasoner unavailable"})
    print(json.dumps({
        "module": MODULE_NAME,
        "version": MODULE_VERSION,
        "cognitive": cognitive,
        "packets": {
            "world_schema": packets["world"]["schema"],
            "avatar_panel_schema": packets["avatar_panel"]["schema"],
            "vr_hud_schema": packets["vr_hud"]["schema"],
            "vr_target_count": len(packets["vr_hud"].get("active_targets", [])),
        },
        "scenario": scenario,
    }, indent=2, default=str))


if __name__ == "__main__":
    _smoke_test()
