# Implementation Plan for the Paper Revision

Stand: 2026-09-13

Dieser Plan enthält nur ganze, in sinnvoller Reihenfolge abzuarbeitende Implementierungs- und Experimentpakete.
Nur die Paketüberschriften sind abhakbar.
Details zur konkreten technischen Umsetzung werden während der Bearbeitung im jeweiligen Paket festgelegt.

Nicht Teil dieses Plans sind ein Reward-Modul oder Reward-Estimator-Training, zusätzliche Ra/Pr-Regime, neue Sensor- oder Aktuatorlayouts, 3D RBC, andere Strömungsprobleme, Hardwareexperimente und zusätzliche RL-Algorithmen.

- [x] **Paket 1 — Neue Varying-IC-Erzeugung**

  Umfang:

  - Direkt einlesbare Corpus-Implementierung unter `Revision/VaryingIC_Corpus`.
  - JLD2-Corpus mit 20 Training-, 1 Validation- und 2 Test-Basiszuständen.
  - Unabhängige Seeds und strikte Trennung der Basen zwischen den drei Splits.
  - Reproduzierbares Sampling mit übergebenem RNG, horizontaler Spiegelung und periodischem Offset.
  - Korrekte Behandlung der Oceananigans-Interior-Felder und des horizontal face-centered $u$-Feldes.
  - Übersichtsplots für Training, Validation und Test.
  - Keine automatische Generierung beim Einlesen der Corpus-Datei.

  Abschluss:

  - Corpus-Erzeugung, Transformationen, JLD2-Persistenz, Plotting und Wiedereinsetzen der Felder in Oceananigans sind geprüft.

- [x] **Paket 2 — Generelle Fixed-IC- und Varying-IC-Run-Files für MAT und IPPO**

  Umfang:

  - Vier eigenständige Run-Files unter `Revision/Run_Files` für MAT und parameter-sharing IPPO unter Fixed IC und Varying IC.
  - Gemeinsame physikalische und numerische Konfiguration; protokollspezifische Modellgrößen aus den jeweiligen Fixed-IC- und Varying-IC-Ausgangsdateien bleiben erhalten.
  - Reproduzierbare, von übergeordneten Runnern über `REVISION_RUN_SEED` gesetzte Seeds; manuelle Läufe behalten einen zufälligen Fallback sowie benannte, getrennte Standard-Ausgabeverzeichnisse.
  - JLD2-Speicher- und Laderoutinen für Agent und Hook nach dem Muster der Originaldateien.
  - Trainingsverläufe, Laufzeiten, zusätzliche Metadaten und die konkrete Experiment-Checkpointplanung werden von späteren übergeordneten Experimentdateien organisiert.
  - Die Varying-IC-Run-Files inkludieren `VaryingICCorpus.jl`; `generate_random_init` unterstützt Split, RNG, Basis-Seed, Spiegelung und Offset und gibt `(result, split, base_seed, mirror, offset)` zurück.
  - Die konkrete Verwendung von Training-, Validation- und Test-Split wird von den späteren übergeordneten Experimentdateien festgelegt.

  Abschluss:

  - Alle vier Kombinationen lassen sich laden und initialisieren; Fixed-IC-Reset, Corpus-basierter Varying-IC-Reset sowie nummeriertes Speichern und Laden von Agent und Hook sind geprüft.

- [ ] **Paket 3 — MAT-Stabilitätsstudie**

  Umfang:

  - Vergleich von `python_like` mit gemeinsamer Value-Chain, LayerNorm,
    Self-Attention vor Cross-Attention und autoregressiver Rückführung der
    Actions.
  - Vergleich von `modified_half` mit separater Value-Chain, ohne LayerNorm,
    Cross-Attention vor Self-Attention und weiterhin autoregressiver
    Rückführung der Actions.
  - Vergleich von `modified_full` mit den Änderungen aus `modified_half` und
    zusätzlicher autoregressiver Rückführung der vorhergesagten Mittelwerte.
  - Ergänzung 2026-12-10 (Reviewer 2, Minor Comment 2): zwei Zwischenstufen
    `modified_value_branch` (nur separate Value-Chain) und
    `modified_attention_order` (zusätzlich Cross-Attention zuerst), sodass jede
    Änderung einzeln zugeschaltet wird. Paper-Namen: Non-modified,
    Modified 1 (`modified_value_branch`), Modified 2
    (`modified_attention_order`), Modified 3 (`modified_half`) und
    Modified 4 (`modified_full`, vollständig modifizierter MAT). 20 neue Runs
    mit demselben Seed-Plan und RL `b48263c`.
  - Revidierte MAT-Defaults mit separater Value-Chain und autoregressiver Rückführung vorhergesagter Mittelwerte; LayerNorm und Self-Attention vor Cross-Attention sind standardmäßig deaktivierte, konfigurierbare Varianten, und sämtliche Legacy-Dropout-Defaults stehen auf `0.0`.
  - Fünf gepaarte Runs pro Konfiguration unter Fixed IC mit jeweils exakt
    2.000 Episoden sowie fünf gepaarte Runs pro Konfiguration unter Varying IC
    mit jeweils exakt 4.000 Episoden.
  - Identische Netzinitialisierung der jeweils vergleichbaren Komponenten und
    identische IC-Auswahlfolgen innerhalb jedes Replikats.
  - Selektiver automatischer Start der Fixed-IC-, Varying-IC- oder aller zehn
    detached tmux-Worker, atomare JLD2-Speicherung nach jeder Konfiguration und
    restart-sichere, beschreibende Ergebnispfade ohne manuelle Laufnummern.
  - Inkrementelle Sammlung aller jeweils vorhandenen gültigen Ergebnisdateien
    mit Paarungsprüfung, maschinenlesbaren Kennzahlen sowie den aus dem
    aktuellen Datenstand möglichen Lernkurven-, Performance- und
    Laufzeitplots; fehlende Protokolle oder Runs sind dabei zulässig.
  - Auswertung von Trainingsstabilität, Fehlläufen, Lernkurven, finaler Performance, Streuung und Laufzeit.
  - Keine gesonderte Dropout-Behauptung oder Dropout-Ablation.

  Implementierungsstand:

  - Worker, Seedplan, Initialisierungs- und IC-Paarungsprüfungen,
    tmux-Launcher, JLD2-Schema und Collector liegen unter
    `Revision/MAT_Stability`.
  - Null-Episoden-Prüfungen für Fixed IC und Varying IC sowie kurze echte
    Episodenläufe prüfen die technische Pipeline vor dem Serverlauf.
  - Das Paket bleibt bis zur Erzeugung und Auswertung aller 30 Produktionsruns
    offen.

  Abschluss:

  - Die Stabilitätswirkung der Änderungen vor und nach Einführung des Mean Tokens ist mit gepaarten, aggregierten RBC-Ergebnissen belegt.

- [ ] **Paket 4 — MAT versus IPPO unter Fixed IC und Varying IC**

  Detailplanung: `Revision/package4.md`

  Umfang:

  - Neudurchführung des MAT-IPPO-Vergleichs unter Fixed IC.
  - Neudurchführung des MAT-IPPO-Vergleichs unter dem neuen Varying-IC-Protokoll.
  - Identische Budgets, Seedpläne und Auswertungsmetriken innerhalb jedes Vergleichs.
  - Checkpointauswahl ohne Zugriff auf die finalen Varying-IC-Testbasen.
  - Aggregierte Lernkurven, finale Performance, Streuung, Fehlläufe und Laufzeiten.

  Implementierungsstand:

  - Seed-/IC-Plan, atomare Worker, Paket-3-Importer, begrenzter persistenter
    tmux-Launcher, deterministische Validation und inkrementeller Collector
    liegen unter `Revision/MAT_IPPO_Comparison`.
  - Null-Episoden-Initialisierungen und vollständige Validation-Rollouts prüfen
    alle vier Fixed/Varying- und MAT/IPPO-Kombinationen vor dem Serverlauf.
  - Das Paket bleibt bis zur Erzeugung und Auswertung der Produktionsruns offen.

  Abschluss:

  - Beide im Paper verwendeten MAT-IPPO-Vergleiche sind mit den neuen Run-Files vollständig reproduziert.

- [x] **Paket 5 — Window-Size-Experiment — GESTRICHEN**

  Status:

  - Dieses Experiment wurde bewusst aus dem Revisionsumfang entfernt und wird
    nicht durchgeführt. Die Paketnummer und der ursprünglich vorgesehene
    Umfang bleiben zur Dokumentation der Scope-Entscheidung erhalten.

  Ursprünglich vorgesehener Umfang — entfällt:

  - ~~Neudurchführung aller Window-Size-Konfigurationen, die im Paper verbleiben.~~
  - ~~Einheitliche Trainings- und Auswertungsbedingungen über alle Fenstergrößen.~~
  - ~~Speicherung der Performance-, Stabilitäts- und Laufzeitergebnisse.~~

  Entscheidung:

  - Es sind keine Implementierung, Produktionsruns oder Auswertung für das
    Window-Size-Experiment mehr erforderlich.

- [ ] **Paket 6 — Minimale GO-Sensitivitätsstudie auf RBC-Daten**

  Umfang:

  - Keine Toy-Studie, sondern eine kleine kontrollierte Sensitivitätsstudie direkt auf den für die Apprentice-Distillation verwendeten RBC-Daten.
  - Variation der wesentlichen GO-Regularisierungseinstellung in einem kleinen vorab festgelegten Bereich.
  - Wiederholung über mehrere Apprentice-Seeds.
  - Auswertung von Validation-Expert-Matching, aktiven SC-Gruppen,
    Trainingsstabilität, Maskenstabilität und numerischen Fehlläufen.
  - Vergleich mit GR unter demselben Auswertungsprotokoll.
  - Der wissenschaftliche Paket-6-Sweep verwendet ausschließlich
    Separate-Channel-Gruppierung. Channel-Coupled, Thresholding und weitere
    Regularisierer folgen in Paket 7/8.

  Implementierungsstand:

  - Die gemeinsame Paket-6/7/8-Infrastruktur unter
    `Revision/Expert_Apprentice_Distillation` enthält die Revision-Kopie des
    Expert-Apprentice-Codes, direkt inkludbares Corpus-Laden, atomare
    Fixed-/Varying-IC-Worker, deterministische Expertauflösung und einen
    persistenten tmux-Launcher.
  - Der Varying-IC-Plan erzeugt 40 Training-Worker aus 20 Basiszuständen und
    zwei Spiegelungen; jeder Training-Worker besitzt alle 96 Offsets.
    Validation und Test verwenden pro Basis-/Spiegelungskombination nur die
    festen Offsets 0 und 20, also vier beziehungsweise acht Episoden. Fixed IC
    verwendet einen Worker und eine Episode.
  - Die Worker speichern globale `3 × 48 × 8`-Sensortensoren statt mehrfach
    überlappender lokaler Fenster. Callback- und echte Ein-Schritt-Tests prüfen
    atomare Speicherung, Split-Merge und bitgenaue Rekonstruktion der
    `360 × 12` MAT-Observation.
  - Der Apprentice-Code verwendet nur noch die kanonischen Methoden `:go`,
    `:gr`, `:group_lasso` und `:growl`. Ein Trainingsschritt ist genau ein
    Optimizer-Update; Regularisierungsstärke, Proximalintervall und ein
    optionaler Finetune-Abschnitt mit fester nativer Maske sind explizit
    konfiguriert. Ergebnisabhängige Stopps, Rollback und zufällige
    Nullgruppenwiederherstellung sind entfernt.
  - Echte Corpus-Validation, reine gruppenkonsistente Maskenerzeugung und das
    gemeinsame Pareto-Archiv sind implementiert. Alle Messwerte und Masken
    bleiben erhalten; nur aktuelle Run-Fronten besitzen Modellcheckpoints,
    wobei alle Masken eines Trainingsschritts genau ein Modell teilen.
    Dominierte Modelle werden referenzbasiert periodisch und final bereinigt;
    der Restart-Checkpoint liegt getrennt unter `resume/latest.jld2`.
  - Paket 6 erzeugt ausschließlich native SC-Kandidaten. Hard-Threshold-
    Kandidaten werden erst in Paket 7/8 ergänzt.
  - Ein reiner Julia-Runner unter `Revision/GO_Sensitivity` führt lokal den
    Fixed-IC-Technikpilot mit Expert-/Corpus-Provenienzprüfung, Resume und
    getrennten nativen beziehungsweise Hard-Threshold-Pareto-Scopes aus. Der
    lokale Runner verwendet bewusst weder Bash noch tmux.
  - Der Plain-Julia-Runner `run_strength_calibration_pilot.jl` rechnet die
    vollständige bisherige Strength-Menge als homogenen Ein-Seed-Block neu:
    Fixed-GC `0.003/0.006/0.01/0.03/0.06/0.09`, Fixed-SC
    `0.0015/0.003/0.006/0.01/0.02/0.03` sowie Varying-GC und Varying-SC jeweils
    `0.003/0.008/0.025/0.04/0.06`. Jeder der 22 Fälle läuft wegen der
    include-time Konfiguration in einem eigenen frischen Julia-Prozess. Alle
    Läufe verwenden exakt dieselbe gepaarte Initialisierung und Batch-Reihenfolge,
    Regressions-Lernrate `2e-4`, 35.000 Fixed- beziehungsweise 50.000
    Varying-Updates. Phase, Lernrate und Budget gehören zur Run-Identität. Die
    Kalibrierung dient zur Festlegung von fünf Produktionsstärken je Protokoll
    und zählt nicht als wissenschaftlicher Paket-6-Sweep.
  - `GO_Sensitivity/launch_tmux.sh` startet standardmäßig alle 22
    Strength-Fälle gleichzeitig als je eine selbstbeendende tmux-Session mit
    eigenem Log. Abgeschlossene Runs werden übersprungen,
    unterbrochene Runs aus `resume/latest.jld2` fortgesetzt.
  - Ein eigener leichtgewichtiger Kalibrierungs-Inspector erzeugt für alle vier
    Protokoll-/Gruppierungskombinationen PlotlyJS-Pareto-Plots über aktive
    Gruppen und logarithmischen autoregressiven Validation-MSE. Alle
    Checkpoints bleiben unverbundene, nach Stärke eingefärbte Punkte; die
    gepoolten nichtdominierten Punkte werden zusätzlich markiert.
  - Der Kalibrierungs-Inspector akzeptiert ausschließlich vollständige
    homogene 35.000/50.000-Update-Blöcke mit Lernrate `2e-4` und kann anschließend alle in deren
    stärkeweisen Pareto-Archiven erhaltenen Kandidaten in echten 200-Schritt-
    Episoden auswerten. Fixed verwendet die eine gemeinsame Episode; Varying
    verwendet alle acht festgelegten Testepisoden. Pro Kombination entstehen
    Expert-/Apprentice-Rewardkurven, ein Return-Boxplot, CSV und JLD2; einzelne
    Episoden werden identitätsgeprüft gecacht. Diese Auswertung ist als
    `calibration_test_diagnostic` gekennzeichnet und darf keine Stärke oder
    Kandidatenauswahl bestimmen.
  - Die technische Kalibrierung bleibt interne Vorarbeit und wird im Paper
    nicht erwähnt. Ihre Testdiagnostik traf keine Auswahlentscheidung; die
    Produktionsauswahl von Paket 6 wird ausschließlich anhand des
    Validation-Expert-Matchings und der nativen SC-Sparsity eingefroren.
  - Ein leichtgewichtiger Fixed-Pilot-Inspector gibt Trainingsmetadaten, den
    vollständigen nativen GO-Verlauf, den finalen Thresholdvergleich und das
    erhaltene Pareto-Archiv aus und exportiert diese Daten als Text, CSV und
    PlotlyJS-Pareto-Plot über aktive Gruppen und autoregressiven
    Validation-MSE, ohne Expert-, Apprentice- oder Resume-Checkpoints zu
    deserialisieren. Der verlängerte Technikpilot verwendet 6.000 Updates; die
    Validation beginnt bei Update 2.000 und erfolgt danach alle 5 Updates.
  - Der Fixed-IC-Pilot-Inspector kann zusätzlich den bestmatchenden nativen
    Archivkandidaten und den MAT-Expert deterministisch über je eine echte
    200-Schritt-Episode auswerten. Reward-, globale Nusselt- und Aktionskurven
    werden identitätsgeprüft als JLD2 gecacht; Rewardvergleich, CSV und
    PlotlyJS-Kurve werden im Analyseordner gespeichert. Dies ist ein technischer
    Einzelvergleich und kein Closed-Loop-Sweep über Sensitivitätspunkte.
  - Die Produktionsstärken sind für Fixed und Varying auf
    `0.0015/0.003/0.006/0.01/0.03` festgelegt. Drei neue Seedpaare werden aus
    `StableRNG(20260810)` erzeugt; GO und GR teilen innerhalb eines Replicates
    Initialisierung und Batchreihenfolge. GR verwendet `0.00004` unter Fixed
    und `0.0001` unter Varying.
  - `Package6Study.jl` und `run_study_worker.jl` implementieren die 30 GO- und
    sechs GR-Produktionsruns mit kurzen Pfaden, atomarem Status,
    Konfigurationsfingerprint, initialem Parameterhash, Resume und expliziter
    Fehlerbehandlung. Fixed läuft 35.000, Varying 50.000 Updates; beide nutzen
    Lernrate `2e-4` und Validation alle 25 Updates ab Update 0.
  - `launch_study_tmux.sh` startet standardmäßig 36 Trainings- und zwei
    Analyse-/Wartesessions gleichzeitig. Er unterstützt Protokollauswahl,
    Preview, Analysis-only und Result-Root; Launchlogs und maschinenlesbare Manifeste liegen unter
    `results/study/launches/<launch-id>/`.
  - Der protokollspezifische Analyseworker auditiert jeweils 15 GO- und drei
    GR-Runs, berechnet Run-/Strength-/globale Fronten, Attainment, Hitting
    Times, Regret, Frontnähe, Exkursionen, Recovery, Resets,
    Archivkonvergenz, Strength-Trends und Maskenstabilität und erzeugt kompakte
    SVGs, einen interaktiven 3D-Plot, CSV/JLD2 und einen englischen Report.
  - `C_match` und gegebenenfalls `C_sparse` werden ausschließlich aus der
    gepoolten nativen GO-Validation-Front ausgewählt und vor jedem Testrollout
    atomar eingefroren. Fixed verwendet danach die gemeinsame 200-Schritt-
    Testepisode, Varying die acht bestehenden Testepisoden. Nur die
    eingefrorenen GO-Kandidaten und der Expert werden getestet; Testergebnisse
    verändern keine Auswahl oder Trainingsentscheidung.
  - Synthetische Metrik-, Pairing-, Status-, Timeout-, Kandidatenmanifest- und
    Plot-Smoke-Tests sind implementiert. Der Launcher-Preview wurde mit 38
    Sessions für beide beziehungsweise 19 für ein Protokoll verifiziert.

  Abschluss:

  - Es liegt genügend RBC-basierte Evidenz vor, um GO entweder mit einer begründeten Konfiguration im Paper zu behalten oder als sekundär einzustufen.

- [x] **Gemeinsame Expert- und Unactuated-Testbaselines**

  - Ein Fixed- und acht Varying-Testrollouts mit den veröffentlichten Experts.
  - Dieselben Testfälle zusätzlich mit durchgehend null gesetzten Actions.
  - Vier parallel startbare, atomare JLD2-Referenzdateien mit Reward,
    vollständigem `state_Nu`, Actions, aggregierten Scores und Provenienz.

- [ ] **Paket 7 — Apprentice Distillation unter Fixed IC mit Pareto-Set-Erzeugung**

  Umfang:

  - Neudurchführung der Fixed-IC-Apprentice-Trainings für die im Paper verbleibenden Regularisierer und Channel-Gruppierungen.
  - Fixed-IC-Training-, Validation- und Testdaten sind identisch.
  - Regelmäßige Apprentice-Checkpoints bis zu einem festen Maximalbudget.
  - Trennung von Apprentice-Checkpointauswahl und anschließendem Hard Thresholding beziehungsweise Mask Extraction.
  - Pareto-Kandidaten aus allen vereinbarten Apprentice-Seeds und Checkpoints.
  - Die beiden Pareto-Messgrößen sind die Gesamtzahl aktiver Inputs und das Expert Matching auf dem Validation Set.
  - Dominierte Kandidaten werden verworfen. Die zu nichtdominierten Punkten gehörenden Apprentice-Modelle und Masken werden gespeichert.
  - Closed-Loop-Simulationen werden auf eine kleine Auswahl aus dem Pareto Set begrenzt.
  - Neudurchführung der Fixed-IC-Vergleiche, Sparsity-Auswertungen, Sensorplots und Tabellen des Papers.

  Abschluss:

  - Das finale Fixed-IC-Modell folgt aus einem gespeicherten und reproduzierbaren Pareto Set statt aus manuellem Stoppen.

- [ ] **Paket 8 — Apprentice Distillation unter Varying IC mit Pareto-Set-Erzeugung**

  Umfang:

  - Neudurchführung der Varying-IC-Apprentice-Trainings für die im Paper verbleibenden Regularisierer und Channel-Gruppierungen.
  - Training-, Validation- und Testdaten stammen strikt aus den jeweils getrennten Corpus-Splits.
  - Speicherung von Basis-Seed, Spiegelung, Offset, Run-Seed, Episode und Zeitschritt in allen Rollout-Daten.
  - Regelmäßige Apprentice-Checkpoints bis zu einem festen Maximalbudget.
  - Trennung von Apprentice-Checkpointauswahl und anschließendem Hard Thresholding beziehungsweise Mask Extraction.
  - Pareto-Kandidaten aus allen vereinbarten Apprentice-Seeds und Checkpoints.
  - Die beiden Pareto-Messgrößen sind die Gesamtzahl aktiver Inputs und das Expert Matching auf dem Validation Set.
  - Dominierte Kandidaten werden verworfen. Die zu nichtdominierten Punkten gehörenden Apprentice-Modelle und Masken werden gespeichert.
  - Die Testbasen werden erst nach Abschluss der Modell- und Maskenauswahl verwendet.
  - Closed-Loop-Simulationen werden auf eine kleine Auswahl aus dem Pareto Set und anschließend auf die finalen Testmodelle begrenzt.
  - Neudurchführung der Varying-IC-Vergleiche, Sparsity-Auswertungen, Sensorplots und Tabellen des Papers.

  Abschluss:

  - Das finale Varying-IC-Modell folgt aus einem gespeicherten, leckagefreien und reproduzierbaren Pareto Set.

- [ ] **Simple-NNA-Studie — Varying-IC-Distillation mit IPPO-artigem Dense Actor**

  Umfang:

  - Codekopie der Paket-8-Pipeline unter `Revision/Simple_NNA_Study`.
  - Ausschließlich GO und GR, jeweils mit GC und SC; Seeds, Strength-Raster,
    100.000-Update-Budget, Batches, Validation-Takt, Thresholds, Pareto-Regeln,
    und Train-/Validation-/Test-Splits bleiben identisch zu Paket 8. Die
    Qualitätsgrenze wird aufgrund der Varying-IC-Erfahrungen strenger auf
    Validation-MSE `0.02` statt `0.03` gesetzt. Nur für GR-SC werden zusätzlich
    alle gepoolten Pareto-Kandidaten vom sparsesten qualifizierten Punkt bis
    einschließlich 17 aktiven Gruppen diagnostisch getestet.
  - Parameter-sharing Dense-Apprentice entsprechend dem Varying-IC-IPPO-Actor:
    zwei gleich breite GELU-Hidden-Layer und ein linearer Action-Head.
  - Nächstmöglicher unveränderter IPPO-Scale `nna_scale=10.2` (`h=102`) mit
    47.432 Parametern inklusive `logσ` gegenüber 47.698 Parametern des MAT-
    Apprentice-Actors ohne separaten Critic-Encoder und Value-Head. Ein exakter
    Treffer ist mit der ganzzahligen gemeinsamen IPPO-Hidden-Breite nicht möglich;
    Ziel, Istwert und Differenz werden in Manifest und Run-Konfiguration gespeichert.
  - Vier getrennte tmux-Launcher-Aufrufe mit gemeinsamer Experiment-ID für
    `go-gc`, `go-sc`, `gr-gc` und `gr-sc`; insgesamt 36 Trainingsworker und vier
    Analyseworker.

  Implementierungsstand (2026-09-08):

  - Dense-Apprentice, Package-8-abgeleitete Worker/Analyzer/Plots, atomare
    Persistenz, vierkonfigurativer Launcher und Architektur-/Manifesttests sind
    implementiert. Die Qualitätsgrenze wurde vor der erneuten Analyse auf
    Validation-MSE `0.02` verschärft; GR-SC erhält zusätzlich den diagnostischen
    Pareto-Testsweep bis einschließlich 17 Gruppen samt Plotmarkierungen; im
    Paper-Maskenplot wird für GR-SC gezielt der 17-Gruppen-Kandidat gezeigt.

  Abschluss:

  - Für alle vier Konfigurationen liegen vollständig ausgewertete, validation-
    selektierte Varying-IC-Ergebnisse vor und sind mit Paket 8 vergleichbar.

- [x] **Paket 9 — Baselines bei gleicher Sensorzahl — GESTRICHEN**

  Status:

  - Dieses Experiment wurde bewusst aus dem Revisionsumfang entfernt und wird
    nicht durchgeführt. Die Paketnummer und der ursprünglich vorgesehene
    Umfang bleiben zur Dokumentation der Scope-Entscheidung erhalten.

  Ursprünglich vorgesehener Umfang — entfällt:

  - ~~Random-Mask-Baseline mit derselben Gesamtzahl aktiver Inputs wie das ausgewählte Sparse-Modell.~~
  - ~~Uniform beziehungsweise geometrisch gleichmäßig verteilte Maske mit derselben Gesamtzahl aktiver Inputs.~~
  - ~~Offline-Screening der Random Masks anhand des Expert Matchings.~~
  - ~~Apprentice-Training und Closed-Loop-Vergleich unter denselben Daten-, Seed- und Testbedingungen.~~
  - ~~Lasso und Standard-GrOWL werden nur dann als Paper-Baselines geführt, wenn sie mit demselben Pareto- und Performanceprotokoll ausgewertet werden.~~

  Entscheidung:

  - Es sind keine Implementierung, Produktionsruns oder Auswertung für die
    Baselines bei gleicher Sensorzahl mehr erforderlich.

- [x] **Paket 10 — Test unter Sensorrauschen**

  Detailplanung: `Revision/package10.md`

  Umfang:

  - Post-hoc-Sensorrauschen ausschließlich während der Anwendung und ohne Retraining.
  - Weißes additives Gaußrauschen mit den gemeinsamen festen Rauschstufen
    `0.0/0.01/0.05/0.10/0.20/0.30/0.40/0.50/0.70/1.00` relativ zu protokollspezifischen kanalweisen
    Datenskalen.
  - Auswertung des finalen dichten Experts, des validation-only sparsesten
    SC-Apprentices und des Paket-6-`C_match`-Kandidaten auf denselben Testfällen
    und gepaarten Rauschrealisierungen.
  - Sparse-Auswahl ausschließlich unter den eingefrorenen SC-Kandidaten durch
    minimale `active_inputs` und danach minimale Validation-MSE bei Gleichstand;
    damit Fixed `go-sc` und Varying `gr-sc`.
  - Zehn Rauschreplikate pro nichtverschwindendem Level und Testfall; Level
    `0.0` importiert die vorhandenen sauberen Baselines ohne Replikate.
  - Getrennte Ergebnisse für Fixed IC und Varying IC.
  - Vergleich des Performanceabfalls relativ zur jeweils ungestörten Auswertung.

  Implementierungsstand:

  - `Revision/Noise_Study` enthält die eingefrorene Manifest- und
    Kandidatenauflösung, exakte Trainingscorpus-Kanalskalen nach Entfernung der
    Positionskodierung, controller-unabhängige gepaarte Noise-Seeds, atomare
    Clean-/Noise-Worker und einen filterbaren restart-sicheren tmux-Launcher.
  - Ein Worker besitzt jeweils eine Kombination aus Protokoll, Controller und
    Rauschlevel und führt alle zugehörigen Fälle und Replikate hintereinander
    aus. Der vollständige Launch umfasst 60 selbstschließende Sessions; über
    wiederholte `--noise-level`-Argumente lassen sich insbesondere nur die
    Ergänzungslevel `0.30/0.40/0.50` beziehungsweise `0.70/1.00` starten.
  - Der erste Produktionslauncher startet bewusst keinen Analysis-Worker; die
    spätere Auswertung folgt als separates Julia-Skript.
  - `Noise_Study/make_paper_figures.jl` erzeugt unabhängig vom Launcher die
    Fixed-/Varying-Noise-Kurven, eine gemeinsame Supplementary-Figure der beiden
    `C_match`-Sensormasken sowie eine CSV- und Markdown-Ergebnistabelle über
    Controller, Rauschlevel und mittleres Testset-`state_Nu`. Ohne Argument
    verwendet es je Protokoll die neueste Experiment-ID; unterschiedliche IDs
    führen nur zu einer Warnung, und noch fehlende Workerresultate werden als
    `NA` erhalten. Die Kandidaten erscheinen in der Reihenfolge Expert,
    `C_match`, Sparse.
  - `Noise_Study/results/results_notes.md` dokumentiert den abgeschlossenen
    Aufbau, die protokollspezifische Berechnung der Kanalskalen, die vollständigen
    mittleren Testset-`state_Nu`-Ergebnisse und die beobachtete Abstufung der
    Rauschrobustheit von Dense über `C_match` bis zum sparsesten Apprentice.
  - Alle 60 Produktionsworker der Experiment-ID `260901_130952` sind vollständig;
    Paper-Tabelle und interpretierende Ergebnisnotizen liegen vor.

  Abschluss:

  - Der Robustheitsverlust von Expert und Apprentice unter Sensorrauschen ist reproduzierbar und quantitativ vergleichbar.

- [ ] **Higher-Ra-Studie — Ra=5e4 und Ra=1e5**

  Detailplanung: `Revision/Higher_Ra_Study/Higher_Ra_Study.md`

  Implementierungsstand:

  - `Higher_Ra_Study/analyze_runs.jl` selektiert je Rayleigh-Zahl den besten
    verfügbaren MAT-Checkpoint nach dem mittleren Reward der letzten 100
    Episoden, validiert und kopiert einen bereits passenden kompakten Expert
    (oder erzeugt ihn andernfalls neu), erzeugt Median-/IQR- und Einzelrun-
    Lernkurven und führt die deterministische Auswertung auf den acht
    zugehörigen Testfällen aus.
  - Expert-Checkpoints, Auswahlmanifest, SVGs und Test-Baselines werden lokal
    unter `Higher_Ra_Study` abgelegt.
  - `compute_unactuated_baselines.jl` ergänzt für beide Rayleigh-Zahlen die
    nicht-aktuierten Referenzen auf exakt denselben acht Testfällen und über
    dieselben 200 Kontrollschritte. Die beiden Run-Files werden prozessisoliert
    geladen; atomare Ergebnisse landen als
    `Higher_Ra_Study/Baselines/<ra>/unactuated.jld2`.
  - Die getrennten lokalen Distillation-Corpus-Pipelines für `ra5e4` und
    `ra1e5` sind implementiert. Sie verwenden jeweils den passenden lokalen
    Expert, Higher-Ra-MAT-Run-File und
    `varying_ic_corpus_Ra5e4.jld2` beziehungsweise
    `varying_ic_corpus_Ra1e5.jld2` mit strikter SHA-256-Provenienz.
  - Pro Rayleigh-Zahl umfasst der gefrorene Plan 40 Train-, 2 Validation- und
    4 Test-Worker im Package-8-kompatiblen kompakten Format. Zwei separate
    tmux-Launcher legen alle Shards unter
    `Higher_Ra_Study/Distillation_Corpuses/<ra>/` ab und überspringen gültige
    vorhandene Ergebnisse.
  - Die restart-sichere GO-/GR-Produktion nach dem Aufbau von Paket 8 ist für
    beide Rayleigh-Zahlen implementiert. Je Rayleigh-Zahl werden nur GO und GR
    mit GC/SC, fünf festgelegten Strengths pro Konfiguration und drei gepaarten
    Replikaten untersucht: 60 Trainings- und vier Analyseworker.
  - Die Maskenschwellen bleiben `0.0/0.003/0.006/0.012`. Jeder Analyseworker
    wählt aus dem gepoolten Validation-Pareto-Front den jeweils sparsamsten
    qualifizierten Punkt unter MSE `0.03/0.015/0.0075`, dedupliziert gleiche
    Selektionen, friert alle Kandidaten vor dem Test ein und wertet bis zu drei
    Kandidaten auf den acht passenden Higher-Ra-Testfällen aus.
  - Separate tmux-Launcher liegen für `ra5e4` und `ra1e5` vor; ein gemeinsames
    Launcher-Skript wird bewusst nicht verwendet.
  - `GO_GR_Study/make_paper_figures.jl` erzeugt je Rayleigh-Zahl eine eigene
    vierteilige GO/GR-×-GC/SC-Pareto-Figur mit allen drei Quality Thresholds
    und den bis zu drei deduplizierten Kandidaten, eine vierteilige
    Sensor-Maskenfigur sowie eine Markdown/CSV-Kandidatentabelle mit Expert
    oben und Unactuated unten. Für die Maskenfigur gilt ein vorab festgelegtes
    Test-Nähekriterium von höchstens 5 % höherem mittleren `state_Nu` als beim
    Expert; darunter wird der sparsamste Kandidat gewählt. Die Tabelle bleibt
    von diesem Filter unberührt und weist für alle getesteten Kandidaten die
    vorzeichenbehaftete prozentuale Abweichung zum jeweiligen Expert aus.

  Abschluss:

  - Für beide höheren Rayleigh-Zahlen liegen reproduzierbar selektierte MAT-
    Experts, isolierte Distillation-Corpora und validierungsselektierte GO-/GR-
    Pareto-Kandidaten samt Closed-loop-Testauswertung vor.

- [ ] **Paket 11 — Additional Experiment: Direct RL Training on a Selected Sensor Set**

  Implementierungsstand (2026-09-06):

  - `MaskedTraining` implementiert den Trainingsrunner und einen analogen tmux-
    Launcher für genau 40 Trainingsworker: zehn pro Fixed/Varying × GC/SC.
  - Auswahl aus den eingefrorenen Paket-7/8-Kandidaten nach minimalen aktiven
    Inputs, bei Gleichstand minimaler Validation-MSE: Fixed GO-GC/GO-SC,
    Varying GO-GC/GR-SC. Die Masken bleiben während des RL-Trainings konstant.
  - Exakte Übernahme der zehn vorhandenen MAT-IPPO-Seedpaare und vollständigen
    Varying-Trainings-IC-Folgen; 2.000/4.000 Episoden mit derselben MAT-
    Initialisierung. Vorhandene Dense-MAT-Runs werden als Referenz wiederverwendet.
  - Ausschließlich Ra=1e4. Nur Agentenbeobachtungen inklusive PPO-`state` und
    `next_state` werden maskiert; Simulation und Rewards sehen alle Sensoren.
  - Atomare Ergebnisse, eingefrorene Provenienz, einzelne Logs, vollständige
    Restart-Erkennung und Fehlerdiagnostik sind vorhanden. Unterbrochene Runs
    starten mit demselben Seed neu; keine Fortsetzung mitten im Training.
  - Die 40 Produktionsruns sind abgeschlossen. `make_paper_figures.jl` erzeugt
    aus den jeweils zehn gepaarten Dense-MAT-, GC- und SC-Runs eine gemeinsame
    Fixed-/Varying-Figure im MAT-IPPO-Stil und Final-100-Statistiken unter
    `results/paper`.
  - Die deterministische Validation-/Testauswertung steht noch aus; das Paket
    bleibt offen.

  Umfang:

  - Reproduzierbarer Runner für direktes RL auf einer bereits ausgewählten und danach festen Sensormaske.
  - Neudurchführung des Dense-versus-Selected-Sensor-Set-Vergleichs unter Fixed IC.
  - Neudurchführung des Dense-versus-Selected-Sensor-Set-Vergleichs unter Varying IC.
  - Die Maske wird in diesem Experiment weder ausgewählt noch während des RL-Trainings angepasst.
  - Identische Seedpläne und Testfälle innerhalb der Vergleiche.
  - Auswertung von Lernkurven, finaler Performance, Stabilität, Simulationsschritten, Datendurchsatz und Laufzeit.
  - Klare Trennung dieses Zusatzexperiments von der Expert-Apprentice-Distillationspipeline.

  Abschluss:

  - Beide im Paper gezeigten Masked-versus-Unmasked-Experimente sind vollständig neu durchgeführt und reproduzierbar.

- [ ] **Paket 12 — Vollständige Neuerstellung der Paper-Ergebnisse und Reproduzierbarkeitsaudit**

  Implementierungsstand Main-Figure-Assets (2026-09-13):

  - `Main Figure/make_assets.jl` erzeugt eine SVG-Asset-Bibliothek aus dem
    gespeicherten Two-Plume-Zustand und der eingefrorenen Varying-IC-GO-GC-Maske
    aus Paket 8 (`260830_231109`): Temperaturansichten der dichten/maskierten
    Sensororte; jeder Punkt repräsentiert alle drei GC-Kanäle. Iteration 2
    enthält zehn Auswahlen von einem bis zu allen zwölf 15-Spalten-Windows,
    jeweils mit Rahmen/Klammern oder nur Klammern, Lila-Abstufungen für Dense
    und Magenta-Abstufungen für Sparse sowie passende Aktuator-/Controller-
    Bausteine. Datenherkunft und alle zwölf lokalen Maskenzuordnungen werden
    geprüft; Provenienz, filterbare HTML-Galerie und PNG-Vorschauen liegen bei.
  - `Main Figure/make_robot_export.jl` exportiert die ausgewählte Variante
    mit allen zwölf Klammer-Windows: Dense oben, Sparse unten, mit je zwölf
    eingefärbten Instanzen der bereitgestellten `robot.svg` anstelle der
    unteren Nummern und Agent-Boxen, ohne Panelüberschriften und Fußzeilen.
    Das SVG enthält die Roboter als direkt editierbare Vektorpfade.
  - `Main Figure/make_bottom_temperature_plots.jl` ergänzt zwei separate
    `bottom_T`-Linienplots der deterministischen Expert-/GO-GC-Outputs für
    genau den dargestellten Two-Plume-Zustand.
  - Die endgültige Main-Figure-Komposition und ihr PDF-Export erfolgen manuell;
    dieser Asset-Schritt schließt Paket 12 nicht ab.

  Umfang:

  - Neuerstellung aller im Paper verbleibenden Abbildungen und Tabellen ausschließlich aus den neuen Revisionsergebnissen.
  - MAT-IPPO-Kurven für Fixed IC und Varying IC.
  - Window-Size-Ergebnisse, sofern sie im Paper verbleiben.
  - Fixed-IC- und Varying-IC-Expert-Apprentice-Vergleiche.
  - Pareto-Plots, Sparsity-Tabellen und Sensor-Pattern-Plots.
  - Baseline-, Sensorrauschen- und Direct-Sparse-RL-Ergebnisse.
  - Mittelwerte, Streuungen, Mediane, gepaarte Differenzen und Rohpunkte, soweit für das jeweilige Experiment vereinbart.
  - Maschinenlesbare Speicherung aller berichteten Zahlen.
  - Rückverfolgbarkeit jedes Ergebnisses zu Run-Konfiguration, Seeds, Checkpoint, Maske, Threshold und Git-Stand.
  - Prüfung auf Split-Leakage und unbeabsichtigte Nutzung der Varying-IC-Testbasen.

  Abschluss:

  - Jede im Paper berichtete Zahl und jedes Resultat-Artefakt lässt sich aus den gespeicherten Revision-Runs reproduzieren und anschließend in `Revision_Workpackages.md` dokumentieren.

### Pareto-Darstellung (2026-09-30)

- Die bestehenden Paper-Skripte von GO Sensitivity, Paket 7/8, Simple NNA und beiden Higher-Ra-Studien wurden neu ausgeführt.
- Größere Vektormarker, blaue Fronten und violette Kandidatensterne folgen dem GO-Sensitivity-Stil; die separate GR-Front in GO Sensitivity behält ihre Methodenfarbe.
- Die reine Anzeigeausdünnung verwendet durchgehend 16 logarithmische MSE-Intervalle, auch für GO Sensitivity. Fronten und eingefrorene Kandidaten verwenden weiterhin alle Evaluierungen.
- Die Paper-PDFs wurden mit `fix_pdf_grid_fills.py` bereinigt; `make_varying_sc_pareto.py` erzeugt erneut die vier SC-Panels im Haupttext. `main_hans2.tex` nennt die aktualisierten Punktzahlen.
- Alle realen Exporte und die Paket-7/8-Tests sowie der GO-Sensitivity-Selbsttest laufen erfolgreich. Der Simple-NNA-Test scheitert auch mit unverändertem HEAD an einer fehlenden synthetischen Trajektoriendatei.

### Pareto style follow-up (2026-09-30)

GO Sensitivity omits attainment bands and curves from the plot and legend; C_sparse uses the violet star and C_match the open gray diamond. Other Pareto clouds use opaque size-6 markers with colors blended 45% toward white. Higher-Ra quality lines are gray and distinguished by dash pattern; their legends contain lines only, and candidate stars have no labels. The 16-bin thinning and scientific results are unchanged. Re-render only; no tests or manuscript prose edits requested.

### Pareto-Farbangleichung (2026-09-30)

- GO-Sensitivity-Wolkenfarben einheitlich auf CIELAB-Abstand 20 zu Weiß gesetzt; die Legende zeigt dieselben Farben. Die übrigen Pareto-Wolken sind 72 % Richtung Weiß gemischt (mittlerer Abstand 22).
- Alle Replikate werden in den Pareto-Wolken und in den GO-Reset-Panels als Kreise dargestellt; die GO-Hauptfigur C/D bleibt unverändert. Die GO-Stabilitätsfigur ist jetzt 2x2 (ohne Archiv-Konvergenz-Panels E/F, deren Code auskommentiert ist) und wird zusätzlich als PDF exportiert.
- Paper-PDFs kopiert und bereinigt; `make_varying_sc_pareto.py` bettet die Package-8-Seite jetzt einmal als Form-XObject ein, statt sie zehnmal zu kopieren.

### Lesbarkeit der Paper-Figuren (2026-09-30)

- Alle Datenfiguren haben effektiv etwa 7,5 pt Schrift bei ihrer LaTeX-Einbindungsbreite, keine Titel im Bild, Log-MSE-Achsen nur mit Zehnerpotenzen und einzeilige Masken-Legenden.
- GO Sensitivity nutzt eine geordnete Viridis-Palette für die Strengths (hell = schwach, dunkel = stark), C<sub>match</sub>/C<sub>sparse</sub>-Notation und Panel-Labels (a)-(d).
- Noise Study erzeugt eine kombinierte zweiteilige Robustheitsfigur; die MAT-/IPPO-/Masked-Figuren heißen auf der y-Achse `Reward (50-episode rolling mean)` und werden zusätzlich als PDF exportiert.
- Im Manuskript: booktabs-Tabellen mit siunitx-Ausrichtung, `adjustbox` statt `\resizebox`, Nusselt-Zahlen in Tabellen mit vier Nachkommastellen, Caption-Korrekturen (magenta Sterne, Higher-Ra-Qualitätslinien und Maskendetails).
