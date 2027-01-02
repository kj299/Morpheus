<!--
SPDX-FileCopyrightText: Copyright (c) 2022-2025, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->

![NVIDIA Morpheus](./docs/source/img/morpheus-banner.png "Morpheus banner image")

# NVIDIA Morpheus

NVIDIA Morpheus is an open AI application framework that provides cybersecurity developers with a highly optimized AI framework and pre-trained AI capabilities that allow them to instantaneously inspect all IP traffic across their data center fabric. The Morpheus developer framework allows teams to build their own optimized pipelines that address cybersecurity and information security use cases. Bringing a new level of security to data centers, Morpheus provides development capabilities around dynamic protection, real-time telemetry, adaptive policies, and cyber defenses for detecting and remediating cybersecurity threats.

## What this fork is for

This fork exists to build one thing: **behavioral analytics that spans all seven OSI layers, feeds a
SIEM, and produces output a detection engineer can reproduce and defend six months later in front of
an auditor.**

Upstream Morpheus supplies the streaming runtime, the per-entity autoencoder, and the feature DSL.
It does not supply the substrate that makes seven layers of telemetry into one story about one entity:
stable identifiers that survive a replay, a way to attribute an IP at layer 3 back to a physical port
at layer 1, windows that close on event time rather than on when the data happened to arrive, and the
per-layer features the detection rules actually need. That substrate is what this fork adds.

The design was written down in full before any of it was built.
[**Predictive Behavioral Analytics Across OSI Layers 1-7**](./docs/source/developer_guide/guides/11_predictive_behavioral_analytics_osi.md)
analyzes the Morpheus codebase in three passes, then specifies the telemetry each layer must produce,
the detection rules worth writing, how to chain layer 1-7 lineage in Splunk down to the configuration
stanzas, and thirteen controls for keeping the output reproducible. Every claim about Morpheus in it
is anchored to a file path, and where a capability does not exist the guide says so rather than
implying the SDK already covers it. The code here implements that guide incrementally; the guide's
[Part 6](./docs/source/developer_guide/guides/11_predictive_behavioral_analytics_osi.md#part-6-gaps-and-build-list)
is the running ledger of what is built and what is not.

### What is built so far

| Area | What ships |
| --- | --- |
| **Lineage substrate** | Deterministic `event_uid` / `link_uid` provenance identifiers, the Community ID flow hash (matching the six reference vectors published by the specification and its normative implementation, plus the bidirectional-collapse property on four flow pairs), time-bounded binding resolution with a fixed tie-break, and event-time window sealing with a lateness horizon and a separate late-arrival stream |
| **TC-0 context store** | Identity and asset facts held bitemporally: each version carries the interval it was true for and the instant the source recorded it, so the store answers what held at a time both as it was known then and as it is known now. A correction is a new version rather than an edit, a retraction ends a fact for exactly the interval it names, and a full daily snapshot is diffed against what is already known so only real changes are recorded -- an absence becoming a retraction from the snapshot onward. Profiles, one fact per group membership, and asset owner, criticality, data classification and peer group, the peer group read from the inventory rather than computed. A point-in-time join attaches the context to any event, by default as known at the event's own time, so a correction recorded next week cannot change what an enrichment of today's events said; a record without the instant its source recorded it is refused rather than stamped with the moment it arrived. The composed pipeline runs under control 13's seven checks over a corpus built from the cases where the two views disagree -- a late leaver, a retroactive correction, a late reclassification -- beside a move recorded on time where they must not. No rules of its own; the layer 7 SaaS and endpoint rules read it |
| **Layer 1 (TC-1)** | Interface counter normalization that tells a counter wrap from a device reboot, transceiver and neighbor novelty, optical power scored against each port's own rolling baseline, a receive-level trend fitted per port over a trailing week and projected to the floor the optic's data sheet gives, published only where the readings sit on a line and the slope stands clear of the noise, link flap counting that catches flaps between two polls, identifier change detection with no period boundary, and port bindings closed into the resolvable intervals the `binding_l1` lookup is built from, which completes the identifier ladder: a chain query now reaches a site, an optic and an LLDP neighbour rather than stopping at a port name. The lookup answers in two tenses: one unbucketed row per port for what is in it now, and beside it a history holding only the intervals that row has overwritten, bucketed at a day, so an investigation into last Tuesday resolves to last Tuesday's optic instead of to the one installed on Wednesday. A port nobody has touched appears in the history not at all, which is what makes it affordable |
| **Layer 2 (TC-2)** | Binding closure into the half-open intervals the resolver consumes, optionally emitting a provisional record the moment a binding opens so live attribution has an answer inside the idle window, the three cardinality features, each port's distinct-MAC count measured against the most it has carried in any hour of its own thirty-day history so a hub reads as a step without a designation list, the gratuitous ARP proportion, and 802.1X authorization timing with unpaired authorization flagged |
| **Layer 3 (TC-3)** | Each connection counted once, whichever routers reported it and whether or not the exporter wrote the reply as a flow of its own; each flow labelled east/west, outbound, inbound, external or local, with the zone at each end, from the estate's own list of its networks, IPv6 and owned public ranges included. Fan-out, fan-in and distinct destination ports per source over a trailing window; destination classification through the shared `parsers/ip.py` rather than a private copy of the rules, with the internal-destination proportion that separates a scan from a browser reaching just as many places on the internet; byte asymmetry and permanent per-source novelty of the destination network; the coefficient of variation of a directed pair's inter-arrival times and payload sizes, which is what beaconing consists of and is scale-free so one threshold covers a beacon every minute and one every hour; and each flow's IP time-to-live against its source's own established value, where one hop is what an interposed device costs. Each host's fan-out, fan-in and byte asymmetry is also measured against the most it has shown in any hour of its own fourteen days, so a scan is a step above the host's history rather than above a number somebody typed, and every flow carries its Community ID, and a second one where a gateway translated it, so both sides of the gateway join. Ten detections ship as saved searches -- the ninth, R-P-L3-009, reads the host segment's trajectory and is counted with it below -- each asserted over a seeded corpus holding a fortnight of ordinary history before its scored hours, together with the case beside it that must stay quiet -- a scan against a DHCP server's Monday checks and a browser, a workstation suddenly reached by many against a DNS server and a server taking on a new service's clients, an upload to a new network against a new download and a nightly backup, a port sweep against a conferencing client's media, a workstation's first remote desktop session into the server zone against an administrator's daily one, an answered inbound connection against an ignored one, a beacon two routers both report, a beacon against a person, a tapped host against a steady one. The composed pipeline runs under control 13's seven checks |
| **Layer 4 (TC-4)** | The thirteen transport features the shipped `abp-pcap-xgb` model was trained on, rolled up per flow per time bin, and a transfer envelope kept per `(src_ip, dst_ip, dst_port)` triple against that triple's own 99th percentile rather than a global threshold. Three departures from the reference preprocessing are corrections rather than preferences: the rollup is a running total instead of a group within whatever message the stream happened to be chunked into, which is the defect determinism control 5 exists to catch; the bin is floored and half-open like every other window in this fork rather than labelled by its end; and the envelope is a percentile only where a hundred prior transfers support one, because below that a 99th percentile by nearest rank is the largest transfer ever seen wearing a percentile's name. The option order, segment size and initial window of each SYN packet make a stack fingerprint, with the operating system family whose stock stack writes that order and whether the host has presented it before. Four of the five detections ship as saved searches, each asserted over a seeded corpus with the case beside it that must stay quiet: a port scan against a workstation whose handshakes complete, a closed-port sweep against a service outage that produces the identical ratio pointed the other way, an exfiltration against a busy host that moves more data in total, and a host whose SYN packets turn to a Linux stack under a browser claiming Windows against one whose browser and stack agree, joined to layer 7 on the machine both resolve to. The fifth, R-B-L4-001, is the shipped model itself: `TC4AbpScoreStage` scores it on the CPU from [the model inventory](./models/inventory/README.md), reproducing every margin the upstream file gives for the 220 rows its conversion was checked on, and no saved search reads its score yet. The composed pipeline runs under control 13's seven checks |
| **Layer 6 (TC-6)** | Client fingerprint novelty per host, certificate issuer novelty per destination -- the address and the server name together, so one address fronting two names is two destinations -- self-signed certificates on connections that left the estate, cipher downgrade against each pair's own historical floor, and declared-versus-detected content type crossing a category boundary. The issuer and cipher rules decline until their entity has a history; the self-signed and content rules answer on a destination's first handshake; and the fingerprint rule answers immediately but is gated on the host having a settled one and on the host being one the asset inventory manages. The harness asserts each of those separately, because "the rule is quiet" means something different in each case. Two judgement tables ship with the rules the guide says they must: an explicit six-tier cipher strength ordering and a media type category map, both of which report what they could not place rather than guessing, and a coverage search that makes that gap visible rather than leaving it as a rule that quietly never fires. Six detections ship as saved searches, each asserted over a seeded corpus with the case beside it that must stay quiet: a settled, managed host acquiring a stack against one the estate has just started seeing and a personal device doing the same, an interception against a delivery host legitimately behind four authorities, an external self-signed certificate against the internal appliance's ordinary one, a downgrade against a pair whose own suite varies, and a file behind a declared image against the re-encodings an estate produces in thousands. The sixth, R-P-L6-006, reads each host's count of distinct client fingerprints as a daily drift stage measures it, keeps a rise that meets R-P-L5-006's two conditions, writes the `host_watchlist`, and fires on the last three days of the host planted to acquire a stack a day and not on the one that acquires two and stops. The composed pipeline runs under control 13's seven checks |
| **Layer 7 (TC-7), DNS, HTTP, SaaS and endpoint** | Subdomain entropy, mean label length and distinct subdomains per registered domain for DNS, with the registered domain found by the full Public Suffix List algorithm -- wildcards, exceptions and the private section -- over the list already bundled with Morpheus. Entropy is measured below the registered domain, where ordinary names score under 2.3 bits per character, rather than over the whole name, where they score 3.0 to 3.7. For HTTP, 4xx and 2xx counts, their ratio and distinct paths per client over a trailing ten minutes, and the user agent's family, operating system and novelty to the client. Both seal on the querying client, and each client's subdomain count, registered domains and distinct paths are measured against its own busiest day over thirty days. DNS adds the share of answers that were NXDOMAIN. A service -- `sni:dst_port`, or `dst_ip:dst_port` without a name -- has its connections, bytes, distinct clients against its own busiest day and new client fingerprints, and its application from the TC-0 mapping. Seven detections ship on these: DNS tunnelling, which counts distinct subdomains among the queries that clear both other conditions rather than across all of a domain's traffic, and enumeration, evaluated as a multiplication so a client that never received a success still fires, both now holding a client with a week of history to twice its busiest day with the literal as a floor; domain generation, many registered domains mostly NXDOMAIN; sensitive data in transit, the shipped SID model finding a government identifier, a password or a key in a request body, the risk record naming what was found and never the body; a service reached by many more clients than its busiest day, one on software it has never seen; and R-P-L7-009, which reads each client's distinct subdomains under one registered domain as a daily drift stage measures it, keeps a rise that meets R-P-L5-006's two conditions and writes the `host_watchlist` -- the slow tunnel it exists for reaches 52 subdomains on its busiest day, half R-B-L7-001's floor, and it fires on that client's last four days; R-P-L7-010 asks the same of each HTTP client's busiest ten minutes of distinct paths, and fires on the slow enumerator's last four days, never more than 110 paths against R-D-L7-005's two hundred; and R-P-L7-011 asks it of the distinct process pairs each host starts in a day, and fires on the build server that takes up its peer's tools one a day, none of them new to its group, which then raises that server's novel `curl` through the watchlist. The DNS and HTTP rows also carry the forecast, the days the line through the rise takes to reach the deterministic rule's floor: eight and nine on the event day. Each of the rules' conditions has a benign case in the corpus that it alone keeps quiet -- a delivery network with random but short labels, a tenant domain with too few names, a reputation agent and an authorized scanner each as busy as their every day, a crawler that mostly succeeds, a broken client hammering a few paths, a browser whose seventy domains resolve, a second service on the same address and port that grows on familiar browsers, and a service on its first day. For SaaS, each operation's record count against the principal's own 30-day 99th percentile for that operation, and the distinct object types reached per Monday-to-Monday week, after the TC-0 context store has attached the principal's group memberships and the object's data classification as known at the time. Two more detections ship on them: bulk data access, where the classification sets the severity rather than gating the alert, and access breadth rising for four weeks with the role unchanged, a watchlist like layer 5's drift rule. Their controls are a routine heavy exporter, one just under five times, a newcomer with no baseline, a denied export, a rise with a role change in it, and a rise too short -- and a role change recorded after the rise, which the rule watchlists because nothing said the role had changed. For endpoint, whether a process's parent and image are a pair neither its host nor its host's peer group has run in thirty days, with the peer group read from the TC-0 inventory as it stood when the process ran, paths case-folded and per-user profile folders collapsed, nothing judged until the history compared against spans a week, and processes that share a second judged against what came before that second rather than against each other. Two more detections ship on it, process ancestry novelty and R-P-L7-011's process breadth trajectory, the integrity level and the host's criticality in the inventory setting the first's severity, and a host keyed so that `FIN-01` and `fin-01` are one; its controls are a compile the host has never run and its peer runs daily, an editor installed under a different user's profile, a pair the host ran last week, and a machine four days old -- while a pair routine in another peer group, and one last seen thirty-eight days ago, fire. All three composed pipelines run under control 13's seven checks |
| **Chained rules** | All five read the scored events rather than other rules' notables, so they fire on pipeline output alone; R-C-002, a new TLS fingerprint followed within the hour by beaconing to the same destination, first read notables and never returned a row until it was rewritten. R-C-001, lateral movement: within thirty minutes and in order, a source's fan-out rising above its own previous hour, a principal's first login from that source to a server, and a process on that server whose ancestry neither it nor its peer group has run in thirty days. No step has to breach a threshold of its own -- the reference campaign reaches half the fan-out the single-layer rule fires on. It joins its steps on values -- the flow's source to the login's, the login's target to the process's host -- because the three layers are sealed on three different entities and no lineage chain holds them all. Its declared join tolerance is two minutes, twice an assumed sixty-second clock offset. Layer 5 gained a target-host novelty feature for it. Asserted over a corpus of one estate, with seven actors each one step short: wrong order, too slow, a known server, another source, a flat fan-out, no new process, and a workstation in place of a server. R-C-004, staged exfiltration: within two hours and in order, a principal's bulk SaaS export, a transfer envelope breach from an address one of their sessions held open at that moment, and a connection from that address to a destination whose certificate issuer nobody in the estate has seen in thirty days -- a feature layer 6 gained for it, kept estate-wide and waiting a week before it answers. Its controls are a breach from another principal's address, a breach after logging off, the corporate issuer, and the export last rather than first; every one of their exports and breaches is a single-layer notable on its own. R-C-005, credential replay across the stack: one principal signing in successfully from switch ports at two sites further apart than the time between allows. The sign-in's address resolves through the estate's DHCP leases to a workstation and through the layer 2 MAC bindings to a port and site, and the travel stage, which gained a column prefix and named locations for it, measures the journey between the two sites' own coordinates -- impossible travel with both ends at a port rather than a geolocation guess. Its controls are two ports at one site, the journey made in three hours, an address no lease names, a lease that had ended an hour before, and a refused second attempt. R-C-003, physical compromise: within four hours and in order, a port's link event or optic change, a vendor that port has never carried behind it, and the device with that MAC reaching the estate's management network, joined on the port and then on the MAC its DHCP lease recorded. Layer 2 gained per-port vendor novelty and layer 3 a management classification for it, and the campaign corpus gained its headquarters desk ports. Its controls are a laptop of the fleet's own vendor, a printer that never reaches management, and a second single-board computer behind a desk switch whose link never moves |
| **Layer 5 (TC-5), deterministic half** | Session assembly from the separate start and stop records most identity providers emit, the digital fingerprinting features this layer is the sweet spot for (`logcount`, `locincrement`, `appincrement`, a device increment, distinct source ASNs per window), hour-of-day and day-of-week deviation scored against each principal's own histogram rather than a population's, implied travel speed between consecutive successful authentications, the failure and multi-factor denial runs that end in a success, and the drift trajectory R-P-L5-006 reads -- velocity, acceleration, the length of the rising run and its total rise in the principal's own standard deviations. The trajectory is measured over daily windows sealed behind the hourly ones, one observation per principal per day. The composed pipeline runs under control 13's seven checks; the five deterministic rules and the predictive one ship as saved searches, and the predictive one fires on the reference corpus for reasons that are arithmetic rather than behaviour, each of them written down. The two model rules ship gated on `model_fallback_used=false`, and returned nothing until the committed models were pinned on 2026-10-09; they return 42 and 28 rows on a search head now. The autoencoder can now occupy the same slot through `morpheus.utils.dfencoder_scorer`, and `run_model.py` runs the composed pipeline with it as its fourth check on the machine with the card. That check failed its first run, on the adapter letting the size of a message's row group reach the model, and passes now that the adapter asks for one row at a time: every row scored identically twice over and again under the batch-split sweep, with the models pinned to a digest of their own weights -- see below |
| **Scoring determinism** | The envelope a scored event is designed to carry and the two hashes inside it, stamped by `DeterminismStampStage` behind the feature stages of all thirteen composed pipelines so that every golden row but the quarantined records carries `determinism_tier`, `pipeline_fingerprint`, `config_hash`, `reference_data` (the digest of the Public Suffix List the process parsed) and `resumed_from_state` and every scored layer 5 row and host row carries `model_version` and `model_fallback_used`, a model manifest resolved once per window that refuses to answer for any other, and entity sharding on a hash that does not change with `PYTHONHASHSEED`. Controls 1, 2, 4 and 12 of the guide's thirteen, built before the model that consumes them because retrofitting determinism onto a running pipeline means re-tuning every threshold |
| **Determinism** | A total row order imposed before any stateful stage, frame canonicalization and digesting, score quantization, and a CI harness running control 13's seven checks against all thirteen composed pipelines -- lineage, layer 1 and 2 telemetry, layer 3 flows, layer 4 packets, layer 5 sessions, layer 6 handshakes, layer 7 queries, requests, SaaS operations and process starts, the TC-0 context store and its point-in-time join, the estate that joins layers 1, 2 and 5 over one hour, the campaign that tells two intrusions across layers 3 to 7, and the host segment that scores each workstation's hour against its peer group's learned model -- over seeded corpora with planted anomalies and the negative controls beside them. The seventh check stops each of them halfway, restores fresh stages from a snapshot of every tracker's state and finishes against the same golden, which is what a process that restarts has to do without losing its baselines |
| **SIEM side** | `TA-morpheus-lineage`, an installable Splunk app (indexes, sourcetypes, KV Store binding lookups, and scheduled searches), validated by AppInspect, a live load into Splunk Enterprise 10.2, and a functional pass against seeded telemetry ([README](./examples/splunk_lineage_app/README.md)); and on 2026-10-05 all forty-eight searches ran on Splunk 10.2.8 over the sample events through `validate/run_search_head.sh`: forty-six returned what `expected_results.json` said, and the other two were the wire sending `null` fields that Splunk compared as values, which the wire now leaves out; on 2026-10-09 the run over the regenerated events returned what was written for all forty-eight, and so did a run that night over the events the learned layer 5 models score, with 166 risk records written and indexed; on 2026-10-10 a run over the events step 9 regenerated returned what was then written for all fifty-two, with 198 risk records written and indexed, and a run later that day over step 10's returned what was then written for all sixty-two, with 209 risk records written and indexed, and a run that night over step 11's returned what was then written for all sixty-six, with the same 209; on 2026-10-15 a run over the events step 12 regenerated returned what was then written for all seventy-two searches, with the same 209 risk records; on 2026-10-16 a run over the events step 13 regenerated returned what was then written for all seventy-five searches, with 213; on 2026-10-17 a run over the events step 15 regenerated returned what was then written for all seventy-eight, with 221; on 2026-10-22 a run over the events the host segment's sourcetype added returned what was written for all eighty then shipped, with 224; on 2026-10-23 a run over the events the daily drift over the TLS and DNS columns added returned what was then written for all eighty-two, with 233; on 2026-10-26 a run over the events the desk spoof and the network inventory added returned what was then written for all eighty-three, with 235; on 2026-10-28 a run over the events the HTTP and process trajectories added returned what was then written for all eighty-five, with 242; on 2026-10-31 a run over the events plan section 3.7 regenerated, the first on Splunk 10.2.8 unpacked from the official tarball rather than in the container, returned what was then written for all eighty-six, with 242, every risk record carrying its rule's `thresholds_hash`; on 2026-11-01 a run over the events plan section 4.1 regenerated, from empty indexes, returned what was then written for all eighty-seven, with 245, R-B-L7-003 its three; and on 2026-11-08 a run over the events plan section 4.7a regenerated under one envelope convention, every lineage identifier new, returned what was then written for all eighty-seven, later that day a run over the events plan section 4.7b regenerated, with a renamed port's polls named as the device reported them, returned what was then written for all eighty-seven, and a run that evening over the events plan section 4.7c regenerated, the network inventory recording each device before its ports, returned what was then written for all eighty-seven, with 245, R-B-L7-003 its three. The network corpus and two searches have changed since, and no run has returned what is written for the eighty-nine the app now ships |
| **Personal data** | An inventory of what the pipeline holds about a person, classified per column and checked against every composed pipeline's golden so a new feature column fails a test until somebody has decided what it says: seventeen columns identify a person or an account, twenty-eight address their device, nineteen locate them, twenty-four are pseudonyms, and two hundred and seventy-three are profile, two hundred and sixty-six of them behavioural -- the largest category is the one the design derives rather than the one it ingested. Beside it a minimization stage that drops or pseudonymizes at the wire boundary, with a keyed HMAC, no default key, stable digests so the per-entity story survives, and a refusal to pseudonymize any column whose domain its own definition bounds. Its limits are asserted rather than noted in passing: a layer 5 record with every name and the desk port digested is re-identified through its own chain one hop down, so this is pseudonymization and never anonymization |
| **First detections** | Twenty-seven of the app's sixty-four detection searches, the layer 1, 2 and 5 rules: twenty-two deterministic, two that read a learned per-principal model, and three predictive; the layer 3, 4, 6, 7 and chained rules are in their own rows above. Five deterministic at layer 5. R-D-L5-003: a principal authenticated from two places faster than the journey can be made. R-D-L5-004: a run of multi-factor denials ended by an approval. The first excludes token refreshes and VPN egress ranges from the measurement *and* from becoming the location the next one is measured against, and one intrusion produces a pair of alerts rather than one. R-D-L5-007, R-D-L5-008 and R-D-L5-009 read the principal's own baselines: a sign-in at an hour their mature history never used, which fires on the planted 03:00 login and not on the service account that signs in at 03:00 every night; a sign-in from a place or device they have never used, once that history is mature; and a run of three or more failures ended by a success, which the fumbled password's two do not reach. R-B-L5-005 reads each session against the principal's own sessions, excludes service accounts and weights by privilege: an office worker's eleven-hour day fires it, and the service account whose last night was its longest stays quiet because it is a service account. R-B-L5-001 and R-B-L5-002 read the model's scores only where a model fitted to the principal produced them: each principal's committed model, trained on the fortnight before the scored week, fires both on the afternoon one principal's account is used from Amsterdam and on the week's other planted departures, and on nobody whose week repeats their fortnight; the joiner scored by the population fallback is never read. Eight at layer 2, R-D-L2-004, R-D-L2-005, R-D-L2-001, R-D-L2-003, R-B-L2-002, R-B-L2-006, R-B-L2-007 and R-B-L2-008: a MAC in two places at once, 802.1X authorization with no authentication in front of it, more MACs than permitted on a single-host port, an address claimed by more than one MAC, a port carrying more distinct MACs than in any hour of its own thirty-day history, which finds the hub and the spoof without the designation list the single-host rule needs, a VLAN carrying a vendor it never has, keyed on site and VLAN, and an 802.1X exchange far slower after retries, or far faster, than the port's own 99th percentile. The first fires on the interval between the two sightings rather than on their end reason, because an estate polls its switches in sequence and a cross-switch spoof is therefore seconds apart rather than simultaneous. The third and fourth depend on a list the estate owns and ship with the hook for it. R-D-L2-001 fires on nothing until its port designation lookup is populated; R-D-L2-003 is the opposite, and fires on every redundancy gateway until its exclusion list is supplied. And eight at layer 1. R-D-L1-001: a transceiver serial that changed on a poll the flap count says the link never moved for, which a physical replacement cannot produce; the corpus's optic swap fires it and a second swap whose link dropped between the polls does not. R-D-L1-002, a received-light step with the transmitter steady, which is a tap; R-D-L1-003, a link flapping ten times an hour, restarts excluded; R-D-L1-006, a neighbour the port has never been cabled to, which is a re-patch or an inserted device; R-B-L1-005, a port running more errors than in any five minutes of its history; R-B-L1-007, a port carrying twice its peak, or a tenth of a trough that was never zero; and R-D-L1-008, read off the switch's own poll rather than a port's, a configuration changed outside the estate's change window, which fires on the change at forty minutes and not on the push inside the first ten. Each fires on the one plant made for it and on no control. The eighth, R-D-L1-010, reads a port's light against the level the network inventory records its link commissioned at, as the inventory knew it at the poll's time, and fires 1.5 dB under it: on the tap, and on the failing optic whose slow decline the median-relative tap rule follows down and never sees. The predictive ones are R-P-L1-009, a device restarting more often in each of three successive periods than the one before, which fires on a reboot storm and not on a single restart; R-P-L1-004, which fits each port's receive level over its recent history and projects the day it meets the optic's floor -- the corpus's failing optic is given hours, and the tap's step beside it is reported as a step rather than a trend -- and R-P-L5-006, which reads the daily drift trajectory, keeps only a steady rise, and fires on two principals, neither of them behaviour: the two whose week repeats their fortnight climb by hundredths a day as their cadence features keep moving after training, measured against a day-to-day spread that is nearly zero. The principals whose week departs all cross the mean ceiling and leave. Each firing is written to a `principal_watchlist` lookup that R-B-L7-002 reads to report a watched principal's exports more loudly. Every predicate is asserted in Python over the planted corpus, the predictive one down to the exact principal-days, and on 2026-10-09 every one of them returned on Splunk 10.2.8 the rows `expected_results.json` says |

Sixty-five stages and fifty-eight supporting modules, covered by 3,611 distinct tests.

### What this fork is not

Being clear about the boundary is the point of writing it down:

- **The collectors are out of scope, at every layer.** Nothing here polls a switch or a router, exports or
  receives flows, captures packets, runs Zeek, or calls an identity provider's, a SaaS audit API's or an
  endpoint agent's interface. What ships starts where a collector's records arrive: a JSON line or a Kafka
  record per [the collector contract](./examples/behavioral_analytics/collector_contract.md), or, for one
  source of every input class, the files that source writes itself.
- **Layers 3, 4, 6 and 7 are built, one of their rules is not, and each input class is read in one source's own format.**
  Twenty-one stages and thirty-two detection searches ship for them, asserted over seeded corpora, and
  thirty have run on a search head over the sample events, each returning the rows then written for it; the two that
  read a flow's direction, R-B-L3-010 and R-D-L3-011, have not. The two
  rules that read a model, R-B-L4-001 and R-B-L7-003, now have one each: `TC4AbpScoreStage` and
  `TC7SidScoreStage` score the shipped `abp-pcap-xgb` booster and SID model on the CPU from [the model
  inventory](./models/inventory/README.md), each held to the upstream model's own outputs or validation set.
  R-B-L7-003 ships as a saved search over a seeded corpus, though Zeek's `http.log`, the HTTP feed read here, does not
  carry the request bodies it scores; R-B-L4-001 has no saved search, because its model scores every flow in the
  corpus above its threshold. IPFIX in a packet capture reaches layer 3 through `FlowRecordNormalizeStage`; Microsoft Entra ID
  sign-in records, as Azure Monitor exports them, reach layer 5, and Zeek's `ssl.log` with `x509.log`,
  `http.log` and `dns.log`, the Microsoft 365 audit log and Windows System Monitor events reach layers 6 and 7,
  all through `morpheus.utils.collector_schemas`, as do the readers for the other classes, from SNMP and RADIUS to the
  CMDB ([the list](./examples/behavioral_analytics/README.md)). Each is tested on a fixture in its format against the
  committed sample, and the sign-in mapping is held to the one `examples/upstream_reuse/evaluate.py` measures.
  Not read yet:
  - NetFlow v9, sFlow and cloud flow logs at layer 3;
  - Windows Security 4624/4625 and Kerberos logs from a domain controller at layer 5, which carry the
    `target_host` the Entra ID feed cannot;
  - a live packet capture at layer 4: a capture file is read by `collector_schemas.packets`, and the upstream DOCA
    path was removed in the repository audit;
  - a proxy's own log, and the content types an inspecting proxy reports, at layers 6 and 7, which Zeek
    cannot see inside TLS;
  - BIND query logs;
  - any source of process events other than System Monitor.

  Each of those is one more mapping onto the same columns.
- **A correlation chain now spans three layers, and the two ways it could have cheated are tested.** The
  estate pipeline runs layers 1, 2 and 5 over one hour of one estate and carries each principal down to
  the port they sat at: a supplied directory takes `user_principal` to `dot1x_identity`, and the 802.1X
  bindings take that to the port, whose key is layer 1's `entity_key` byte for byte. Fifteen chains hold
  all three layers. The remote worker the directory does not name reaches no port and shares no chain
  with one, and a sign-in made after the hour's last 802.1X exchange reaches no port either, because a
  binding is an interval rather than a lookup. Attribution that is confidently wrong would be worse than
  a chain that stopped at two layers, so both are asserted and the harness was sabotaged four ways to
  prove they bite.
- **The layer 5 scoring path runs end to end, with a learned model per principal in the slot.** Seven
  feature stages run under control 13's seven checks against a three-week corpus, the five deterministic
  rules ship as saved searches, and the determinism controls the scoring path needs -- the envelope, the
  pinned manifest, the stable sharding -- were built ahead of it. `TC5ScoreStage` now gives `mean_abs_z`
  and `max_abs_z` a producer, resolving each entity to the model its manifest pins and refusing a row
  from another window. **It takes a scorer rather than training one**, which is what lets the path be
  tested where there is no Torch and no card, and what keeps training a scheduled job over history
  rather than something a stream does to the data it is scoring.
- **The scores in the composed pipeline are model output, from models trained before the week they
  score.** The session corpus runs a fortnight of ordinary habits before its scored week. Each principal
  with a fortnight has a `morpheus.models.dfencoder` autoencoder fitted to it alone, trained once on the
  CPU by `examples/layer5_model/train_models.py` and committed as plain numbers -- weights, input scaling and
  the training losses' scaling -- under `examples/layer5_model/models/`. CI has no Torch, so a NumPy forward
  pass scores them, in float64 so a score is a property of the row rather than of the machine; wherever Torch
  imports, a test puts the same numbers back into the upstream class and checks the two agree. The manifest pins
  each principal to a digest of their model's numbers and declares where training ended, and the fortnight's rows
  reach the golden with no score and no model named, because a model asked about its own training rows reports
  memorization. A joiner with no fortnight is scored against the population fallback, fitted on the same
  fortnight, and her rows say `model_fallback_used` is true.
- **R-B-L5-001 and R-B-L5-002 return rows, and the first finding is about calibration.** One principal's
  account is used for an afternoon from Amsterdam, on a device and to applications it has never used, with
  nothing the deterministic rules call impossible; both model rules fire on every sign-in of it, and on the
  week's other planted departures, and on nobody whose week repeats their fortnight. The scores are not
  calibrated: a feature the fortnight never varied has a training-loss spread of a rounding residue, so any
  change scores in the thousands, and the thresholds of 6 and 2 read as "departed from the fortnight." The
  `*increment` features are cumulative, so after the afternoon the account keeps firing until a model is
  trained on a window that includes it. And the deterministic novelty rule, R-D-L5-008, misses the afternoon
  altogether: its first sign-in from Amsterdam failed and carried the first-seen flags, and the rule reads
  successes only. All three are asserted and recorded rather than tuned away.
- **The model's scoring path is reproducible all the way through the pipeline, and that is now measured
  rather than assumed.** On 2026-12-31 at 20:49 UTC, on the same RTX 5000 Ada card with
  `torch==2.14.1+cu126`, `examples/layer5_model/run_model.py` trained a per-principal autoencoder on the
  layer 5 corpus's fortnight for six principals, with 40, 40, 40, 56, 40 and 14 rows, and passed all four of
  its checks: **the model's double run was identical and its scores agreed across batch sizes 1, 8 and 64,
  and the composed pipeline with those models behind `TC5ScoreStage` gave the same 155 scores twice and
  again under the batch-split sweep.** That is controls 1, 3 and 5, measured, on the PyTorch this tree ships.
  The run of 2026-11-20 at 15:57 UTC, with `torch==2.4.0+cu124`, trained six models with the same weight
  digests, so ten minor versions of PyTorch changed neither what was fitted nor the pipeline's largest score.
  The pipeline scores the week after the fortnight, so its `pipeline_mean_abs_z_max` of 5691.5504 is the
  uncalibrated out-of-sample score the session models' findings above describe, not a sign of trouble. The
  batch check now compares unrounded scores within 1e-5 of their size: the GPU picks its matrix kernels by
  batch shape, the scores moved by at most 2.0e-6 of themselves, and the first attempt on 2026-11-20 failed
  only because one of bob's scores sat on a rounding boundary and rounded to 0.2973 one way and 0.2974 the
  other. The run before those, on 2026-10-03 at 23:53 UTC, passed on the five principals the corpus then had,
  with 105 scored rows and a `pipeline_mean_abs_z_max` of 2.3823, and repeated the first passing run, on
  2026-09-19 at 23:17 UTC. Had any of them failed, R-P-L5-006 -- a rule about a score rising by fractions of a
  standard deviation -- would have been measuring the model's own jitter, and every threshold tuned against it
  would have been tuned against noise.
- **The fourth check earned its place by failing.** Its first run, on 2026-09-13, was reproducible twice
  over and not reproducible under the batch-split sweep. The adapter was handing the model a frame whose
  shape was the size of whatever row group a message happened to carry, and a network is not
  shape-invariant to the last decimal; `drift_rise_sigmas` divides a rise by the spread of a few nearly
  equal scores, so a seventh-place difference in a loss arrived as tenths in the column a rule reads. The
  adapter now asks for one row at a time. Across the failed run and the passing one the five weight
  digests are identical and `pipeline_mean_abs_z_max` is 2.3823 in both, so training is reproducible
  across days and the repair changed how rows were handed over rather than what was fitted or what it
  scored.
- **What that run does not establish is that the model detects anything.** Five principals over one week
  is far too little data to train an autoencoder that detects anything, no claim is made that it does,
  and the artifact carries that caveat in a field of its own so it travels with the numbers rather than
  living in a document beside them. That run trained on the week it scored, on the corpus as it was; the
  runner now trains on the fortnight and scores the week after it, through the same pinned scorer CI uses,
  and passed on a card that way on 2026-11-20. A fortnight of six principals is no more a training set than a week
  of five was, so what the committed models show is narrower than detection and worth having: a learned
  score reaches the SIEM, is pinned, is reproducible, and its first false positives -- two principals who
  never change, climbing by hundredths a day under R-P-L5-006 -- are known and written down.
- **Hosts have a learned score too, from a model of their peer group.** A host-score corpus of ten
  workstations over three weeks runs its flows, TLS handshakes and process starts through their own layer
  stages, resolves each to `host_key`, and `EntityFrameStage` reduces the three to one row per machine per
  hour: the fan-out step, the internal-destination ratio, the byte asymmetry, the client fingerprints offered
  and the novel process pairs. `train_models.py --hosts` fits one autoencoder per peer group on the
  fortnight, and one over every host as the population, and commits them under
  `models/host_models.json`; the host manifest pins each inventoried host to its group's model, so the
  laptop that joins in the scored week is scored by the finance model from its first complete hour and the
  kiosk in no group by the population, with `model_fallback_used` saying so. `TC5ScoreStage` scores the
  frame on `host_key`, and a daily `TC5DriftStage` gives it a trajectory: the workstation planted to drift
  rises every scored day, a daily mean of 0.7 on the first and 379 on the last, and is the only host whose trajectory meets R-P-L3-009's two
  conditions, which are R-P-L5-006's without its ceilings; the one planted to change once scores about 70 from that day and does not climb. The scores
  are as uncalibrated as the principals': the first fit learned that a host's count of client fingerprints
  never moves, because no host's did in the fortnight, and scored the first new one in the billions; the
  corpus now updates each host's browser on a different day of the fortnight, as an estate does. The rows
  reach the SIEM on a sourcetype of their own, `morpheus:score:host`, Behavior summary rolls their scores into
  `peak_z` on the machine, and R-P-L3-009 reads the trajectory and watchlists the drifting host on its last three
  days, from the first the drift stage calls mature; R-B-L7-004 reads that `host_watchlist` and reports a watched
  host's novel process pairs more loudly. The daily drift over the TLS and DNS columns followed in their own
  pipelines: in the presentation and application pipelines a daily `WindowSealStage` and
  `TC5DriftStage(aggregate="max")` measure `ja4_client_distinct` per host and `dns_subdomains_per_domain` per
  client, R-P-L6-006 and R-P-L7-009 read the trajectories with R-P-L5-006's two conditions and write the same
  `host_watchlist`, and on the search head they returned the creeping host's last three days and the slow
  tunnel's last four. Plan section 3.3 added the HTTP and process trajectories, R-P-L7-010 over
  `http_distinct_paths` and R-P-L7-011 over the distinct `endpoint_pair` values a host starts in a day
  (`aggregate="distinct"`), and gave every trajectory its forecast: the least-squares line through the current
  rising run, the next window's value, and, where a rule's floor is known, the windows until the line reaches it.
- **The rule thresholds are placeholders** unless a rule says otherwise. They are starting points for
  tuning against an estate's own data, not calibrated values.
- **"Predictive" is a claim the guide qualifies rather than asserts.** Three of its four mechanisms are
  forward-looking in a defensible sense. The fourth, the premise that autoencoder reconstruction error
  rises during reconnaissance and staging, is a hypothesis this work does not establish, and a deployment
  should validate the lead time against its own incident history before promising prediction to
  anyone.
- **GPU execution mode has been measured on one machine and nowhere else.** On 2026-09-05 the 203
  `gpu_mode` variants were run for the first time, on an NVIDIA RTX 5000 Ada Generation Laptop GPU
  (compute capability 8.9, driver 596.58) under WSL2: **226 passed, 2 failed, 55 skipped**, and both
  failures are in upstream Morpheus files (`test_deserialize_stage_pipe`, `test_write_to_file_stage_pipe`)
  rather than in anything this fork adds. Every stage and utility added by then passed in GPU mode. The suite
  was re-run on 2026-09-06 with the two parity repairs below in place -- **231 passed, 2 failed, 55
  skipped**, the same two upstream failures and nothing else.
- **On 2027-01-01 every `gpu_mode` variant this fork had passed on a GPU, and so did everything else the conformance
  run holds, across all thirteen composed pipelines.** At 01:39 UTC, `ci/scripts/gpu_conformance.sh` ran on that same
  card (driver 597.34) at commit `da56e561`, the merge of pull request #194: the marked tier **1,061 collected, 1,061
  passed**; the tier carrying no mode marker **4,611 collected, 4,609 passed, 2 skipped**; the C++ tier **57 of 57
  passed**; and the wider upstream suite **951 passed, 7 skipped**. Nothing failed in any tier, and both pytest tiers
  reconcile exactly against what pytest collected. It is the first committed run with PyTorch 2.14.1, which pull
  request #192 moved from 2.4.0, and with the package versions #194 raised. Importing Torch first loaded the system's
  C++ library, which is older than Morpheus needs, so the environment's was put first by hand with `LD_PRELOAD`;
  pull request #195 makes the containers do that themselves, and no run has used an image built since.
  `python3 ci/scripts/gpu_verdict.py` lists every commit since the last committed verdict that changed the GPU path.
- **On 2026-12-31 every `gpu_mode` variant the fork then had passed on a GPU, and so did everything else the conformance
  run held, across all thirteen composed pipelines.** At 16:12 UTC, `ci/scripts/gpu_conformance.sh` ran on that same
  card (driver 597.34) at commit `d41c008a`, the merge of pull request #188: the marked tier **1,061 collected, 1,061
  passed**; the tier carrying no mode marker **4,602 collected, 4,600 passed, 2 skipped**; the C++ tier **57 of 57
  passed**; and the wider upstream suite **951 passed, 7 skipped**. Nothing failed in any tier, and both pytest tiers
  reconcile exactly against what pytest collected. The flow stitching, traffic direction and connection joins that
  #188 added passed on a card for the first time.
- **On 2026-12-30 every `gpu_mode` variant the fork then had passed on a GPU, and so did everything else the conformance
  run held, across all thirteen composed pipelines.** At 22:53 UTC, `ci/scripts/gpu_conformance.sh` ran on that same
  card (driver 597.34) at commit `dde930e2`: the marked tier **1,031 collected, 1,031 passed**; the tier carrying no
  mode marker **4,402 collected, 4,401 passed, 1 skipped**; the C++ tier **57 of 57 passed**; and the wider upstream
  suite **921 passed, 7 skipped**. Nothing failed in any tier, and both pytest tiers reconcile exactly against what
  pytest collected. It is the first device run to pass since 2026-11-19, so `AgenticHuntStage` (2026-11-25) and the
  event clock's recovery from an unset first row and from a long silence (2026-12-26) passed on a card for the first
  time. An earlier run that day, at commit `af6fa71`, ended `failed` and is not committed: every GPU and C++ test
  passed, and two unmarked tests failed over a folder of build leftovers on that disk, which pull request #185 fixed.
- **On 2026-11-19 every `gpu_mode` variant the fork then had passed on a GPU, and so did the C++ core's own
  tests, across all thirteen composed pipelines.** At 20:51 UTC, `ci/scripts/gpu_conformance.sh` ran on that
  same card (driver 596.71) at commit `98a46b2a`, the tree of pull request #135: the marked tier **1,018
  collected, 1,018 passed**; the tier carrying no mode marker **3,332 collected, 3,331 passed, 1 skipped**; the
  C++ tier, built from the fork's sources for compute capability 8.9, **57 of 57 passed**, 33 of them tests that
  need a device and had never run before; and the wider upstream suite, run for the first time with its Git LFS
  fixtures fetched, **918 passed, 7 skipped**. Nothing failed in any tier, and both pytest tiers reconcile exactly
  against what pytest collected. It is the first device run since 2026-10-09, so the host segment's pipeline, the
  layer 3 to 7 base class, the two models scored on the CPU, the C++ build and everything else merged in between
  ran on a card for the first time. It took three attempts that day, none of the earlier two committed. The
  September container image lacked `xgboost` and `onnxruntime`, which the two scoring stages need. With those
  installed, 17 tests failed: every second run, in one process, of the four pipelines that build their estate
  context with a CPU pipeline of their own, which switched Morpheus's process-wide C++ mode off under a
  configuration frozen for the GPU. The CPU tiers could not see that, since CPU mode wants the switch off anyway;
  pull request #135 fixed it, and this run is the tree with the fix.
- **On 2026-10-09 every `gpu_mode` variant the fork then had passed on a GPU, and so did everything else it
  added, across all twelve composed pipelines it then had.** At 22:17 UTC, `ci/scripts/gpu_conformance.sh`
  ran on that same card (driver 596.71) over tiers that are total: the marked tier **760 collected, 760
  passed**; the tier carrying no mode marker -- where the default execution mode on a machine with a card is
  the GPU -- **1,971 collected,
  1,970 passed, 1 skipped**. Nothing failed in either, both exited cleanly, and both counts reconcile exactly
  against what pytest collected. The one skip is the test for a sourcetype nothing produces, which has no
  cases left to run because every sourcetype now has a producer; the six skips of September were all of that
  kind. The tiers reconciled across machines too: on that day the same two collected 760 and 1,961 on a machine
  with no card, the marked tier identical to the device and the unmarked one exactly ten fewer, the same offset
  every run has shown; they collect more with every step since.
  That covered all forty-six stages then shipped and **all twelve composed pipelines**, each of whose GPU output
  matched the golden the CPU path generated, through the canonical rendering with floats quantized to four
  places, and the cross-mode parity test over all twelve corpora -- nine of them compared on a card for the
  first time -- alongside the rest of control 13's checks, the stage parameter liveness registry, the
  first-detection corpus and the Splunk validation package, in GPU mode. It is the run of step 6's tree: the
  four golden files that gained `resolution_methods` and the resolver code that writes it, on a card for the
  first time. It supersedes the run at 15:20 UTC the same day, 759 and 1,959 collected, before step 6, and the
  run of 2026-10-04 at 03:56 UTC, 750 and 1,925, before the nine parity variants existed; both passed the same way.
  Until the run of 2026-11-19 above, nothing merged after that run had been on a card: the trees of steps 9 to 16, step 8's host segment and the two
  model scoring stages, section 3.2's network context stage and section 4.4's partition merge and step 16's shard split, which
  section 4.5 moved into the package -- seventeen of the sixty-two stages, among them `TC3BaselineStage`, `TC1RateStage`, `TC1DeviceStage`,
  `FlowRecordNormalizeStage` and `EntityFrameStage`, twenty-four of the sixty-two detections, the thirteenth
  composed pipeline and every golden file those steps regenerated -- carry `gpu_mode` and `gpu_and_cpu_mode`
  variants that waited for it. Each run vouches for the commit it names and no later one;
  `ci/scripts/gpu_verdict.py` counts what has changed on the GPU path since. What a device run does not
  reach is the `cpu_mode` assertions -- the estate ladder and its negative controls among them -- which are
  CPU statements by construction. What it does not cover is the model: the conformance tiers score through
  stubs, so the autoencoder behind the adapter is measured by `run_model.py` and not here. The wider upstream
  tier **skipped itself**, because that checkout's `tests/tests_data` fixtures were unfetched Git LFS
  pointers, so nothing here is a claim about the upstream suite. One card, and the GPU tiers are not in CI;
  the CPU tiers ran there on every push and pull request from 2026-10-03 to 2026-10-12, and no Actions run of
  any workflow is recorded after that, through the thirteen pull requests #87 to #99, because Actions had been
  switched off for the repository; it was switched on again on 2026-10-24. Those merges
  were checked by hand -- the affected test files for every one, the two tiers in full for most, and both tiers
  in full on 2026-10-22, 4,354 passed and 3 skipped on the tree that ships the host score -- which is a weaker statement than a recorded run and is the one this file can make.
  It took two failed runs to get here,
  and what each found is recorded below, after the September parity repairs it repeated. This verdict
  supersedes 455 and 935 on 2026-09-20 (which covered the four composed pipelines and twenty-six stages that
  existed then, and first carried `torch==2.4.0+cu124` beside the RAPIDS stack in one process), 448 and 935 on
  2026-09-19, 429 and 913 on 2026-09-07, and before those an earlier 353 collected and 353 passed, which was
  narrower than it read -- see the bullets below, one per defect, each of which produced an artifact saying
  `passed` while measuring less than it claimed.
- **Two earlier verdicts were narrower than they read, and both defects were in the runner.** The first
  selected from a list that was not total: it omitted `test_community_id_stage.py` and
  `test_column_assign.py`, and later the five TC-5 stage files, so "227 of 227" was 227 of the variants
  the list happened to name. The second counted from streamed output with a pattern that stopped at the
  first space, so fifteen tests whose parametrized identifiers contain one -- a saved search called
  `R-D-L5-004 - Multi-factor fatigue`, an entity-key case that is three spaces -- ran, passed, and were
  not counted, while the artifact reported a pass and named the last of them as where the run died. The
  tiers are now kept total by a test that identifies this fork's files by their copyright header, and
  the counts are **reconciled against what pytest collected**, so a total that does not add up is a
  failed verdict rather than a quiet one. A better pattern was not the repair; the reconciliation is.
- **A third narrowing, and the same shape as the first two.** The marked tier named the whole
  `tests/morpheus/determinism` directory, which reads as complete. It is not: `-m gpu_mode` selects the
  29 tests in the five files that carry a mode marker, and the other six files -- the stage parameter
  liveness registry, the first-detection corpus, the representation invariance suite, the end-to-end MAC
  spoof, the Splunk validation package -- carry none, so **320 of that directory's 349 tests were
  deselected on every GPU run this repository has rendered a verdict from**, including the 353 above.
  The test that keeps the tiers total could not have caught it, because it exempted the directory from
  the marker check on the grounds that a directory has no markers to check, which excused the one entry that
  most needed checking. Directory entries are gone; every entry is a file,
  nothing is exempt, and that change alone grew the unmarked tier from 508 tests to 890. What the 353 covered it still
  covers, control 13 included; what it never covered now runs.
- **A fourth defect, in the counting rather than the selection, and it was two errors that nearly
  cancelled.** The first run over total tiers reported 378 of 379 in the artifact while pytest's own
  summary said 379 passed. Three of those tests spawn subprocesses, and a subprocess's pytest output
  lands in the parent's log, so two names appeared twice and were counted twice while the three tests
  they displaced went unattributed. An off-by-one is what it looked like; two independent errors of
  opposite sign is what it was. Adding up streamed lines had been the default for three revisions and
  was the wrong one: a run that finishes has already been counted, by pytest, in a line it prints for
  the purpose. That tally is now the authority, and the line-by-line reading is the fallback for a run
  that crashed before writing one -- which is the only case it was ever needed for. The tally is
  authoritative about what pytest ran, not about what it was asked to run, so it is still reconciled
  against the collected list. Before that, the same run had parsed **zero** of 379: pytest puts an
  outcome on the next line when the identifier does not fit the terminal, and every identifier in that
  tier carries a `[gpu_mode]` suffix. The artifact now names what went unaccounted rather than only
  counting it.
- **The two modes did not agree, and the per-stage runs could not have told us.** Every one of those 203
  variants passes, and the composed telemetry pipeline still produced `arp_count_in_window = 3.0` on a GPU
  where the CPU golden holds `3`. Nothing raised. cuDF's `to_pandas` cannot put a null inside an integer
  column, so it widens the column to float64 and writes NaN -- and every windowed count here is null on
  the rows belonging to other telemetry classes. The conversion is not where it happens: collecting the
  classes fills that column with gaps for every other class's rows, and a plain integer column cannot
  hold one, so the fill widens it. Integer columns are now carried in a type that admits a gap, in both
  modes, before anything is joined, which also cost the golden fourteen columns' worth of trailing `.0`
  and is the better rendering. The lineage pipeline agreed across modes throughout.
- **Fixing that exposed a second place with the same cause.** Seven columns stayed wrong --
  `auth_attempts`, `link_flaps`, `link_flaps_in_window` and the four interface counter deltas -- and the
  fill was not what widened them: they were float64 before the fill saw them. `WindowSealStage` buffers
  on the host, and a device integer column holding a gap cannot cross as an integer, so it came back to
  the device as a float. What identified it was a column that was fine: `arp_count_in_window` is written
  by the same helper on the same line shape, and differs only in having a value on every row. The
  confirming detail was the one telemetry class that skips sealing, whose own gap-bearing integer columns
  were the only ones never flagged.
- **Control 13 is now verified in both execution modes.** On 2026-09-06, on the same laptop GPU, both
  composed pipelines ran in GPU mode against the same corpus and matched the same golden. The rest of
  control 13 followed: check 1 is a property of the corpus builder and has no execution mode, and checks
  2 through 6 -- the double run, the cross-restart, the golden, the batch-split sweep, and the
  permutation check with its negative control -- now run against both pipelines in either mode.
  **Fifteen GPU variants where there had been two, all passing.** One card, and not CI.
- **The obvious repair was tried first and was worse.** Asking the conversion for types that can hold a
  gap fixes integer columns and breaks every other kind: object columns start yielding `pandas.NA` where
  they yielded `None`, and stage code testing `value is None` stops recognising a missing value. Measured
  on the same GPU, that turned three failures into nine, all of them null-handling tests across the ARP,
  auth, binding-resolver and lineage-stamp stages. It is recorded here because the reasoning for it was
  sound and the result was not.
- **The artifacts of the runs quoted here are committed**, under `ci/artifacts/` and, for the model runs, under
  `examples/layer5_model/artifacts/`, exactly as the runners wrote them. `test_verdict_artifacts.py` tests what this
  file and the guide quote of the newest run and of the two failed ones against their fields, and
  `test_readme_inventory.py` the tests each passing run collected, passed and skipped. A new run is
  committed beside them, named for the minute it finished, and the newest is the one the documents must quote.
- **The October verdict took two failed runs, and the September defect was behind most of both.** The first,
  on 2026-10-03 at 23:52 UTC, was the first device run of the eight composed pipelines and twenty stages added
  after 2026-09-20, and of 750 tests 21 failed and 8 raised errors. `TC3ReachStage` iterated a cuDF series to
  classify destinations, which a device series refuses. Eight of the new corpora collected their output with a
  plain `to_pandas`, so gap-free integer columns widened to float when the classes were concatenated -- the
  defect fixed above for the telemetry pipeline, in collectors that never carried the fix. And
  `sort_for_cumulative_features` crossed to the host the same way, so a `session_start` holding a null came
  back a float. The same run exposed a fifth runner defect: the parser read on past pytest's progress lines
  into its failure report and named a test as where the run died when the run had finished; it now stops at
  the first section header. The second run, on 2026-10-04 after those repairs, failed three golden checks, and
  this time **the GPU was right**: it rendered `status_code` as `404` where the CPU golden held `404.0`. The
  repair had pointed the eight collectors at the library's host-frame helper, which leaves a frame already on
  the host alone, so on CPU the concatenation still widened sixteen columns across three golden files. They
  now use the test helper that applies the rule in both modes, as the other four corpora did, and every
  changed cell in the regenerated golden files and Splunk sample events is a numerically equal integer. A rule
  one mode follows and the other does not is the defect restated, which this file had already said in
  September.
- **A GPU run under WSL2 requires `NUMBA_CUDA_USE_NVIDIA_BINDING=1`.** Without it, Numba's default
  driver bindings read back an invalid CUDA context through the WSL driver shim: `cuCtxGetDevice` yields
  a garbage device number and the process crashes partway through the suite. Setting the variable
  switches Numba to NVIDIA's own bindings and the failures disappear. This is an environment defect
  rather than a code one, but it costs a day to rediscover.
- **The October runs used the dev container, which needs two things the image does not supply.** Started
  with `DOCKER_IMAGE_TAG=dev-260905-amd64 ./docker/run_container_dev.sh`, the container is removed on exit,
  so `./scripts/compile.sh` runs on every start. The build's default CUDA architecture list failed to
  compile `matx_util.cu` on an `atomicAdd` overload; building for the card's own architecture,
  `CMAKE_ARGS="-DCMAKE_CUDA_ARCHITECTURES=89"` for compute capability 8.9, compiles. And `pyarrow` fails
  to import, partway through the build, for want of `libgflags.so.2.2`; `conda install -c conda-forge
  "gflags=2.2.*"` supplies it, and has to be repeated in every new container from that image. The dev
  environment now pins `gflags` 2.2, so an image built from this tree carries it.
  `scripts/compile.sh` and `ci/scripts/fork_cpp.sh`, which builds the C++ core and its tests for CI and for the
  conformance run, now target the card's own architecture by themselves, so `CMAKE_ARGS` is no longer needed for
  that. The locked environment of `fork_cpp.sh` pins `gflags` 2.2.
- **The September image also lacks the two model libraries.** The SID and ABP scoring stages, added on
  2026-10-25, need `onnxruntime` and `xgboost`, which that image predates; without them the November run failed
  their tests with `ModuleNotFoundError`. `conda install -c conda-forge --freeze-installed xgboost onnxruntime`
  supplies both, in every new container, until the image is rebuilt. Running a single test file by hand under
  WSL2 also needs `export NUMBA_CUDA_USE_NVIDIA_BINDING=1` first: `gpu_conformance.sh` sets it, `pytest` alone does
  not.

## What you would have to collect

The collectors are out of scope for this fork, so the question a deployment asks first is what its own
data mesh or lake has to land before any of this runs. That is answered in full in
[Part 2 of the guide](./docs/source/developer_guide/guides/11_predictive_behavioral_analytics_osi.md#part-2-telemetry-class-requirements),
including the complete field list per class. What follows is the short version, and the constraints that
are easy to get wrong.

### The envelope comes first, and it is not optional

**Every record from every layer carries the same fourteen fields before it reaches Morpheus,** except the three the
pipeline stamps (`ingest_time`, `event_uid`, `entity_key`) and `telemetry_class`, which the segment names. They are
what make ordering total, lineage traceable and features comparable across sources. The ones a
lake design usually gets wrong:

| Field | Why it matters |
| --- | --- |
| `collector_seq` | Strictly monotonic per `collector_id`. This is the tiebreaker that makes the total order total. Without it, two events at the same nanosecond order differently on every run. |
| `event_time` vs `observed_time` vs `ingest_time` | Three distinct times. `event_time` is when it happened, `observed_time` when the sensor saw it, `ingest_time` when Morpheus received it. |
| `clock_source`, `clock_offset_ms` | Records beyond a configured bound are quarantined rather than dropped: `EnvelopeValidateStage` holds a record whose clock is unsynchronized or more than a second out and sends it to `morpheus:quarantine`, where `Pipeline health - refusal rate` counts it. A device whose clock is wrong by years is a real thing, and one such record can expire every open binding at once, which is why every stage that keeps event-time state also refuses a time far ahead of their stream. |
| `sampling_policy` | `full`, `1:N` or `adaptive:<params>`. Any rate-based feature is uninterpretable without it. |
| `collector_id`, `tenant_id` | Who sent the record and whose it is. Required on every score sourcetype, and the key of the platform's own health record: `PipelineHealthStage` writes one per window, collector, class and tenant to `morpheus:health`, and measures each feed's volume against its own thirty days. |
| `entity_key`, `osi_layer` | The behavioral subject for that class and the layer it came from. The subject differs per layer -- see the table below. Both are stamped by `EnvelopeStampStage` at the tail of each class's segment; searches that group by layer and entity drop any row missing either. |
| `chain_anchor`, `chain_anchor_source` | What the record's correlation chain is rooted on, and which column supplied it. A layer 2 observation the ladder resolved to a port roots on the port and shares the port's `lineage_id` across layers; `chain_anchor_source` says it got there through the binding table rather than by direct observation. A layer 5 authentication roots the same way once a directory and the 802.1X bindings have carried its principal down to a port, which is what makes a chain span three layers. |
| `origin_hash`, `event_uid` | Deterministic identity, so a score can be traced back to the bytes that produced it. |

Two rules govern it, and both are the kind that only hurt later:

1. **`ingest_time` never appears in a detection rule or a feature.** It is when your pipeline happened to
   be running, not when anything happened.
2. **An unavailable field is explicitly null with a reason code, never defaulted to a plausible value.**
   Three months into an investigation a defaulted value is indistinguishable from an observed one.

**Fix these at the collector, not in the pipeline.** Patching the envelope downstream is how lineage
silently breaks.

### What each layer needs

Status is what this fork does with it today, not what the guide specifies.

Read is how many of the required fields Part 2 lists for the class a stage or a shipped search reads; the rest are specified and not yet read.

| Class | Entity key | Where it comes from | Status here | Read |
| --- | --- | --- | --- | --- |
| **TC-0** Identity and asset context | user, asset, port, device, VLAN | HR system, IdP groups, CMDB, asset and network inventory | Five stages ship: an identity, an asset, an application and a network producer -- the application producer the application-to-server mapping a CMDB holds, keyed on a server's address and port, and the network producer a port's commissioning receive level and what each port, device and VLAN is for, keyed as the telemetry keys it -- and the point-in-time join that attaches context to an event. **Bitemporal** is a hard requirement: valid time *and* transaction time, or you cannot answer "was this user in Finance on March 3rd" | No fixed list |
| **TC-1** Physical | `site_id:device_id:port_id` | SNMP interface tables, optical transceiver diagnostics, LLDP/CDP neighbors, patch-panel inventory | Eight stages ship, the newest keyed on the switch or router itself rather than a port: its restarts against its own history, its configuration changes against the change window, and its routing table's churn | All but `admin_status`, `duplex` and `poe_draw_watts`, which Part 2 names as unread |
| **TC-2** Data link | `mac_address`; `site_id:switch_id:port_id` for a port and `site_id:vlan_id` for a VLAN | Switch MAC tables, 802.1X/RADIUS accounting, ARP tables, DHCP leases, wireless controller associations | Five stages ship: the baseline stage measures each port's MAC count and each VLAN's vendor count against their own thirty days, the authorization stage each exchange against its port's 99th percentile, and the binding stage ends a binding where the source says it ended | 13 of 19 |
| **TC-3** Network | `src_ip`, and the directed pair | NetFlow v9, IPFIX, sFlow, VPC and cloud flow logs, firewall session logs | Seven stages ship, among them `TC3StitchStage`, which counts a connection once, `TC3DirectionStage`, which labels it east/west or north/south, and `TC3BaselineStage`, which keeps each host's hourly peaks over fourteen days, and ten detections with them; `FlowRecordNormalizeStage` takes IPFIX, read from a capture by `morpheus.utils.ipfix`, into this record | 7 of 23 |
| **TC-4** Transport | `flow_id`, plus `community_id` for cross-tool joins | The TC-3 sources with per-packet detail, Zeek `conn.log` | Three stages ship, carrying the thirteen features the shipped `abp-pcap-xgb` model was trained on, the stack fingerprint each SYN carries, a per-triple transfer envelope, and that model's score from the model inventory; `community_id` ships beside them and is verified against the reference vectors | 10 of 18 |
| **TC-5** Session | `user_principal`, plus `session_id` | Identity providers, Kerberos KDC, RADIUS accounting, VPN concentrators, RDP and SSH session logs, MFA providers, Windows security events | Seven stages ship, enriched from the identity context: the newest scores rows against the model the manifest pins for their entity, and the session stage measures each session against the principal's own | 12 of 21 |
| **TC-6** Presentation | `ja4_client`, plus `certificate_fingerprint_sha256` | TLS inspection points, Zeek `ssl.log` and `x509.log`, load balancer logs, certificate transparency | Four stages ship, and six detections with them; a destination is the server name at the address where the handshake carries one | 9 of 20 |
| **TC-7** Application | Varies: `user_principal` for SaaS, `src_ip` for DNS and HTTP, `sni:dst_port` (or `dst_ip:dst_port`) for a service, `hostname` for endpoint | HTTP proxies and WAFs, DNS resolvers, SaaS audit APIs, database audit logs, API gateways, EDR | Six stages ship, DNS, HTTP, service, SaaS, endpoint and the SID model's score, and eleven detections with them; R-B-L7-003 reads request bodies, which a content-inspecting proxy records and Zeek does not | 14 of 29 |

### Four constraints that decide whether the features mean anything

- **Counters must arrive as raw monotonic totals with `sysUpTime` beside them, not as deltas.** A raw
  counter cannot be told from a wrap or a reboot without the uptime beside it, and a feature computed from
  the difference of two raw readings across a device restart is a large negative number that looks like an
  event. `TC1NormalizeStage` produces the deltas, the interval and the wrap and reset flags from those two
  inputs; a collector that subtracted first would be subtracted from twice, and one that omitted the uptime
  would turn every reboot into an event.
- **TC-0 must be bitemporal.** It is the smallest and most valuable dataset in the architecture, and a
  non-bitemporal CMDB can only answer questions about the present.
- **Ordering is the pipeline's job, but the inputs have to make it possible.** Sort before any cumulative
  feature; `IncrementColumn`-style features are order-dependent and an unsorted batch silently produces
  different features and different scores. This is the most easily missed defect in the whole design,
  because the output stays plausible.
- **Retention has to match across the lake and the SIEM.** Scored events and everything derived from them
  are kept 395 days, the thirteen months the guide asks for, and the binding lookups here assume 400, so a
  binding always outlives the events it attributes. The index retention and the expiry job that prunes
  against it must agree; tests compare all three, because they fail silently when they drift apart.

### Clock drift, which is three problems wearing one name

Every join in this architecture is a join on time, so time is a shared coordinate across sources that do
not share a clock. Three distinct things go wrong and only the first is what people mean by drift:

- **Drift.** Two clocks disagree. An NTP-disciplined host is typically within a few milliseconds; an
  undisciplined one is anywhere from seconds to hours out, and a device with an unset real-time clock is
  out by years.
- **Granularity.** Sources have different native precision. Packet capture is sub-microsecond, identity
  provider logs are milliseconds, NetFlow exports are commonly whole seconds, and an SNMP poll is a
  sample every 30 to 300 seconds. Joining a coarse layer to a fine one has a precision floor that no
  amount of clock discipline removes, and a rule written as though both sides were precise is measuring
  the polling interval.
- **Export lag.** A NetFlow active timeout can hold a flow open for a minute before exporting it. The
  `event_time` is right; the arrival is late. That is a watermark problem, not a clock problem, and it is
  what `WindowSealStage`'s lateness horizon and separate late-arrival stream exist for.

**What is most sensitive here, in order.** The single most fragile predicate this repository shipped was
R-C-002's `gap > 0`: the *sign* of a difference between a layer 6 event and a layer 3 event from two
independent sensors. Sub-millisecond disagreement inverts it, and an inverted sequence is not a missed
detection that looks missed -- the rule simply does not fire. Every chained rule now declares a join tolerance of
two minutes instead, twice an assumed sixty-second offset, and lets a step precede the one it follows by that much.
Below that:

| Feature | How drift moves it |
| --- | --- |
| Impossible travel (R-D-L5-003) | Speed is distance over elapsed time. The one-second floor in [`geo_velocity`](./python/morpheus/morpheus/utils/geo_velocity.py) bounds the arithmetic, but drift that makes the second authentication appear *before* the first has the row treated as out of order and not measured at all -- a real journey that silently carries no score |
| MAC in two places (R-D-L2-004) | The gap is measured between sightings on two switches polled in sequence. Each switch's own offset adds directly to that interval and can carry it across the threshold in either direction. Measured: a minute of spread between switch clocks loses the corpus's cross-switch spoof, and the same minute between *collector* clocks loses nothing at all, because both sightings arrive through one MAC table feed whose error cancels |
| Session duration | The start and the stop routinely come from different systems. Their disagreement is the duration's error bar |
| 802.1X exchange timing | The switch stamps one end and RADIUS the other |

**How much of this is real, measured.** [`examples/clock_skew/run_experiment.py`](./examples/clock_skew/README.md)
spreads the clocks across a window of a given width, re-runs the composed pipelines over the same seeded corpora,
and reports at what width each of the sixty-four shipped detections changes what it accuses. What it can say
depends on the clocks each corpus has, so the sixty-four split three ways. **Thirty-eight read inputs from clocks that
genuinely disagree**: the layer 1 and 2 rules are untouched by a minute of spread except R-D-L2-004, which is
immune to collector skew and fails at a minute of switch skew, as the row above says; the layer 3 rules hold to a
minute on their routers' clocks but two: R-P-L3-005 loses one rise at a minute, and R-B-L3-002 loses a beacon two
  routers both report once their clocks are more than two seconds apart, because the reports no longer read as one flow; the host drift rule is
untouched by a minute across the three collectors whose records meet in one row of the host frame; process ancestry is untouched
by a minute across seven hosts' clocks, and so are the two rules that read a machine resolved through the DHCP
server's and the inventory feed's clocks, R-B-L6-001 and R-B-L4-004; and the chains hold to ten minutes, five
times their two-minute join tolerance, then four of them first break at 800, 1400, 4000 and 7201 seconds -- the first
three by **accusing a control** the corpus planted for them to stay quiet on, before they lose their attacker, and
R-C-005 by losing its attacker -- while R-C-003, whose first two steps come through one poller, holds to the three
hours the ladder reaches. **Twenty-four read inputs that all come through one clock** in a corpus with several, so their
sweep is a uniform shift: all twenty-four are unmoved, the daily trajectories over a host's TLS stacks and a client's
subdomain counts and R-B-L7-003's request bodies among them. R-P-L5-006 appeared
to fail at one millisecond under the reference arithmetic and did not -- a hundred and twenty-seven of the layer 5
corpus's three hundred and eighty-five authentications sit exactly on an hour mark, an event on a boundary changes
hour under an offset of one nanosecond, and moving the same events into the middle of their windows leaves a full
minute of spread changing nothing. Under the learned models a millisecond still moves those rows' scores and no
longer moves what the rule accuses. Boundary proximity is the variable, not the size of the error. **Two are not
measured**, because the SaaS corpus arrives through a single collector and a lone clock cannot disagree with itself;
the artifact says `"one clock"` for them rather than reporting a tolerance it never tested. The cross-layer chains
keep their span at every width, while fifteen of 1045 ARP observations change their attribution -- ten fall back
to their own address and five acquire a port --
reach and attribution are different properties and do not fail together.

**What the pipeline does about it, and what it does not.** [`event_clock`](./python/morpheus/morpheus/utils/event_clock.py) protects
stateful stages from a single catastrophic timestamp -- a clock wrong by years driving the expiry horizon
past every open binding at once -- by refusing a time further ahead of the stream's own progress than
`max_clock_skew_seconds` allows. It is deliberately **not** a drift correction, and its week-long default
will not notice a device an hour out. Nothing here silently corrects a timestamp, because a corrected
value is a defaulted value and three months later it cannot be told from an observed one.

**The burden therefore sits on collection.** Four things worth requiring:

1. **`clock_source` and `clock_offset_ms` on every record**, not per host per day. They are what let an
   investigation say whether a five-second gap was real. Records beyond a configured bound are
   quarantined for review, never dropped.
2. **PTP rather than NTP wherever ordering across sources decides an outcome** -- the same capture point
   feeding layers 3, 4 and 6 is the case that matters.
3. **Prefer a hard join to a time-window join.** The guide distinguishes the two: a hard join is exact
   equality on a shared identifier (`flow_id` between layers 4 and 6, `session_id` between 5 and 7), and
   it is immune to all three problems above. Reach for a time window only when no identifier is shared.
4. **Set `max_clock_skew_seconds` to something your estate justifies.** The default is a week because it
   is aimed at the catastrophic case; an estate that knows its clocks are disciplined to milliseconds
   should say so, and one that cannot make that claim should know it cannot.

A rule whose outcome turns on a sub-second difference between two independently clocked sources is not a
detection, it is a coin weighted by your NTP configuration. Write it as a hard join, widen it past the
disagreement you can actually bound, or do not ship it.

### What comes back out

The pipeline emits every sourcetype the shipped app parses -- see
[`siem_sourcetypes`](./python/morpheus/morpheus/utils/siem_sourcetypes.py), which names each one's producer
and would say, for any stanza shipped ahead of its producer, exactly what would have to be built.
`TA-morpheus-lineage` is an installable Splunk app for the consuming side
([README](./examples/splunk_lineage_app/README.md)).

**Start with layer 5.** The guide's sequencing argues for it and so does the collection cost: identity
provider logs are already centralized in most estates, the entity is unambiguous, and layers 5 and 7
carry most of the standalone detection value. Layers 1 and 2 have the highest collection effort and the
lowest standalone value: they earn their place by completing the ladder, not on their own.

## Documentation
### Using Morpheus
* [Getting Started with Morpheus](./docs/source/getting_started.md) - Using pre-built Docker containers, building Docker containers from source, and fetching models and datasets
* [Morpheus CLI Overview](./docs/source/basics/overview.rst) - Brief overview of the `morpheus` command line interface
* [Building a Pipeline](./docs/source/basics/building_a_pipeline.md) - Introduction to building a pipeline using the command line interface
* [Morpheus Examples](./docs/source/examples.md) - Example pipelines using both the Python API and command line interface
* [Models](./models/README.md) - The model inventory the fork's stages score with, and the data files kept beside it
* [Developer Guides](./docs/source/developer_guide/guides.md) - Covers extending Morpheus with custom stages


### The behavioral analytics work in this fork
* [Predictive Behavioral Analytics Across OSI Layers 1-7](./docs/source/developer_guide/guides/11_predictive_behavioral_analytics_osi.md) - The design guide this fork implements: codebase analysis, per-layer telemetry requirements, detection rules, Splunk lineage chaining, and the determinism controls
* [Behavioral Analytics Retrospective](./docs/source/developer_guide/guides/12_behavioral_analytics_retrospective.md) - What the fork can say today about the behavior of users, systems, network objects, nodes, applications and platforms, scored per entity class on eight dimensions, with eighty-nine verified gaps and the sixteen-step plan filed as issues
* [List of available Morpheus stages](./docs/source/stages/morpheus_stages.md) - The `Lineage` and `Telemetry` sections list sixty-three of the sixty-five stages added here, and the SIEM wire stage and its sink are under `Output`
* [Splunk Lineage App](./examples/splunk_lineage_app/README.md) - The SIEM half, as an installable Splunk app
* [Agentic AI Hunting](./examples/agentic_ai_hunting/README.md) - Twelve hunts for malicious behavior by and through AI agents, served to threat hunters as Claude Code skills (`.claude/skills/`), to agents as an MCP server, to pipelines as `AgenticHuntStage`, and to SIEMs as SPL, KQL and Sigma. [Importing the hunts into your own agentic hunter](./examples/agentic_ai_hunting/README.md#importing-the-hunts-into-your-own-agentic-hunter) gives the steps for an MCP client, a Python program, a shell and Claude Code

### Modifying Morpheus
* [Getting Started with this Fork](./docs/source/fork_getting_started.md) - An environment, a first pipeline and the tests, without a GPU or a container
* [Contributing to this Fork](./docs/source/developer_guide/fork_contributing.md) - The CI jobs, how to run each one here, and what a change has to update
* [Repository Audit](./docs/source/developer_guide/guides/13_repository_audit.md) - What was kept, removed and rebuilt from upstream, and why
* [Contributing to Morpheus](./docs/source/developer_guide/contributing.md) - Covers building from source, making changes and contributing to Morpheus

Full documentation for the latest official release is available at [https://docs.nvidia.com/morpheus/](https://docs.nvidia.com/morpheus/).
