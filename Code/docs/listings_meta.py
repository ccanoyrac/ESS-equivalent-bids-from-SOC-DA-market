r"""Descriptions of every function and script block, for the code listings (build_docs.py adds the code itself, the line
numbers and the page numbers). Text is LaTeX; \code{...} prints code names. Update an entry when its code changes.

Entry: id, title, target, what, inp, out, called, model, steps (list), vars (list of (name, meaning, symbol)).
target = ("f", file, function | Class | Class.method)  or  ("b", file, first-line regex, last-line regex | None).
"""
VERSION = "v4, code review step 1 (system.py, run options, run\\_all.py), 15 Dec 2026"

TITLE_LISTINGS = r"""
\begin{titlepage}
{\LARGE\bfseries Code listings\par}\vspace{4pt}
{\large The functions of the M2 experiments, with their code\par}\vspace{2pt}
{\large Companion to the code map (read both side by side)\par}\vspace{20pt}
\begin{tabular}{@{}ll@{}}
Prepared for & Carlos Canoyra, MSc thesis (DTU)\\
Date & 15 December 2026\\
Code state & branch \code{code-review-system}: clean code, \emph{persistence} owners, step 1 of the review\\
\end{tabular}\vspace{20pt}

\textbf{How to use this document.} Every function is shown in the same way: a box saying what it does, what goes in
and out, who calls it and which part of the model it carries out; then its steps, in the notation of the model; then the
code itself, with the line numbers of the file; and, for the larger functions, a table of the variables with the symbol
of the model each one stands for.

Part I covers the scripts that run the experiments, in the order a run goes through them: launcher, options, world A,
world B. Part II covers the library \code{Code/m2}: the system, the SOC programme, the battery owner, LEAR and the
hourly market. Part III covers the tools: the rebuilt offer prices of the figures, the computation times and the
reproduction test. Section 1 lists all functions with their page, and Section 2 maps the symbols of the model to the
names in the code.

This document is generated from the code by \code{Code/docs/build_docs.py}: the listings and the line numbers are always
those of the current files. Non-ASCII characters in the code (Greek letters, dashes, the euro sign) are written out in
ASCII here.

\textbf{Code review.} Step 1 (\code{m2/system.py}) gave readable names to the constants and variables of the system and
to the keys of the battery and case dictionaries; see the glossary. Steps 2 to 5 did the same for \code{m2/soc_design.py}, \code{m2/owner.py}, \code{m2/lear.py} and \code{m2/hourly_market.py}. The scripts
(\code{world_a.py}, \code{world_b.py}, \code{run_all.py}) still use some short local names; they are renamed last.
\end{titlepage}
"""

GLOSSARY_INTRO = r"""Battery $e$ is a dict \code{S} (the list of all batteries is \code{ess} or \code{ESS}); its keys are given
in the code column. Case = one day of the system (dict). World A results: one dict per day; world B results: \code{H},
one list entry per day."""

GLOSSARY = [
    (r"$T,\ \Delta t$", r"\code{T}, \code{DT}; case \code{T}, \code{dt}", r"24 hours per day; 1 hour per period"),
    (r"$D_t$", r"case \code{D[0, t]}", r"demand of hour $t$ (MW), scaled DK1 gross consumption"),
    (r"$R_t$", r"\code{generators[0]['blocks'][0][1]}", r"renewables available in hour $t$ (MW), free"),
    (r"$c_j,\ \bar q_j$", r"\code{block_cost}, \code{block_mw}", r"marginal cost and capacity of thermal block $j$ (100 blocks)"),
    (r"$K$", r"\code{THERMAL_CAPACITY_MW}, \code{thermal_mw}", r"thermal capacity, 210 MW"),
    (r"$k$", r"\code{scale}", r"factor that scales DK1 to a mean demand of 200 MW"),
    (r"$a_e$", r"\code{eta_charge}", r"MWh stored per MWh charged (0.86--0.94)"),
    (r"$b_e$", r"\code{inv_eta_discharge}", r"MWh taken from storage per MWh discharged, $1/\eta^{\mathrm{dis}}$ (1.00--1.06)"),
    (r"$\gamma_e$", r"\code{retention}", r"share of the stored energy kept from one hour to the next (1)"),
    (r"$\varepsilon_e,\ \zeta_e$", r"\code{wear_charge}, \code{wear_discharge}", r"wear cost per MWh charged / discharged (equal, 0.5--5 EUR/MWh)"),
    (r"$\underline s_e,\ \bar s_e$", r"\code{soc_min}, \code{soc_max}", r"energy limits (MWh)"),
    (r"$s_{e,0}$", r"\code{soc_start}", r"energy at the start of the day (MWh)"),
    (r"$\bar p_e,\ \bar g_e$", r"\code{p_charge_max}, \code{p_discharge_max}", r"power limits (MW), energy / 2 h"),
    (r"$\bar w_e$", r"\code{w_account} (as built), \code{wfix}, \code{W_}", r"accounting value of stored energy (35--45 EUR/MWh)"),
    (r"$w'_e$", r"\code{w48}, \code{wv}; \code{w_account} after it is overwritten", r"end value the battery sends (world A) or uses for its bids (world B)"),
    (r"$p_{et},\ g_{et},\ s_{et}$", r"\code{p}, \code{g}, \code{s}", r"charge, discharge (MW) and stored energy (MWh) of battery $e$ in hour $t$"),
    (r"$q_{jt},\ x_t$", r"\code{q}; last block of \code{q} (\code{shed})", r"thermal block output; load shed at VOLL"),
    (r"$\lambda^\star_t$", r"world A \code{lam}", r"optimal price of the SOC design (dual of the balance)"),
    (r"$\lambda^B_t$", r"world B \code{lam}, \code{P}", r"cleared price of the hourly market; price history of world B"),
    (r"$\lambda^{\text{no}}_t$", r"\code{lam0}", r"prices without storage"),
    (r"$\hat\lambda_t,\ f^1,\ f^2$", r"\code{fc}, \code{fcn}, \code{F}, \code{F1}, \code{F2}", r"forecasts: common (by type) and own, of today and tomorrow"),
    (r"$\pi_t,\ \nu^\uparrow_t,\ \nu^\downarrow_t$", r"\code{pi}, \code{nu_up}, \code{nu_lo}", r"value of stored energy; multipliers of the upper / lower SOC limit"),
    (r"$u_t,\ c_t$", r"\code{u}, \code{c}", r"bid price to charge; offer price to discharge"),
    (r"$p^0_t,\ g^0_t$", r"\code{p0}, \code{g0}", r"planned (and offered) charge and discharge"),
    (r"$\psi$, VOLL", r"\code{PSI}, \code{VOLL}", r"real-time premium (10 EUR/MWh); value of lost load = price cap (1000 EUR/MWh)"),
    (r"$\delta$", r"\code{DELTA}; \code{dl} in \code{end_value}", r"price spread of the planned block (0.01 EUR/MWh); 1\,\% of $\bar s$"),
    (r"$SW,\ V,\ \Delta SW$", r"\code{SW}, \code{V}, \code{dSW}", r"welfare of the day, value of storage, loss of world B"),
    (r"$W$", r"\code{W}, \code{window}, \code{TYPES}", r"LEAR training window (days); window of each owner (0 = no LEAR)"),
]

# files whose functions must all have an entry
CHECK_FILES = ["run_all.py", "m2/experiment.py", "m2/system.py", "m2/soc_design.py", "m2/owner.py", "m2/lear.py",
               "m2/hourly_market.py", "figures/offers.py", "tests/test_reproduce.py"]
COVERED_BY_CLASS = {"_LP"}          # its small methods are listed with the class
EXTRA_OK = {"Lear", "Lear.__init__", "Lear._inputs_today", "Lear._inputs_tomorrow", "_median_where", "_style"}

E = []


def add(**k):
    E.append(k)


# ============================================================ Part I: running the experiments
add(id="ra_set", title="settings (run\\_all)", target=("b", "run_all.py", r"^HERE = ", r"^N_GRID"),
    what="Paths of the results and logs, one thread per job for the numerical libraries, and the storage grid.",
    out=r"\code{OUT}, \code{LOG}, \code{ENV}, \code{E_GRID}, \code{N_GRID}", model=r"$E\in\{48,\dots,1600\}$ MWh, $N\in\{1,\dots,200\}$")
add(id="ra_jobs", title="jobs(scope)", target=("f", "run_all.py", "jobs"),
    what="The list of runs: 2 short test jobs, or the 4 main runs and the 50 grid runs (largest storage first).",
    inp=r"\code{scope} = \code{test} or \code{full}", out="list of (run name, owner type, arguments)",
    called=r"\code{__main__}, \code{summary}",
    steps=[r"test: lear1 and perfect, $E=192$, $N=10$, 12 days from 15 Jan",
           r"main: \code{lear1}, \code{lear3}, \code{persistence}, \code{perfect}, 800 MWh, 100 batteries, from 1 Oct, $W=84$",
           r"grid: every $(E, N)$ with \code{lear1} and \code{perfect}, from 15 Jan, $W=56$"])
add(id="ra_fin", title="WORLD\\_A\\_READY, world\\_b\\_finished(file\\_b, options)", target=("b", "run_all.py", r"^WORLD_A_READY = ", r'return saved\["ndone"\]'),
    what=r"\code{WORLD_A_READY}: one signal per lear1 job, set when its world A is ready (the perfect job of the same configuration waits for it). \code{world_b_finished}: a world B file counts as finished only if it holds every day of the run; \code{world_b.py} saves every 20 days, so a stopped run leaves a file with fewer days (\code{ndone}) and is done again.",
    inp="path of the world B file, options of the job", out="True / False", called=r"\code{run}")
add(id="ra_run", title="run(job)", target=("f", "run_all.py", "run"),
    what="One job: world A (unless its file exists), then world B. Perfect owners copy the lear1 world A of the same configuration.",
    inp="(run name, owner type, options)", out="(run name, status, seconds)", called=r"\code{__main__} (thread pool)",
    steps=[r"perfect: wait for the lear1 world A (\code{WORLD_A_READY}) and copy \code{dk1_bench<run_name>.pkl}",
           r"world B finished (\code{world_b_finished}): skip",
           r"run \code{world_a.py} if its file is missing (log \code{A<run_name>.log}); set the signal of this job",
           r"run \code{world_b.py} (log \code{B<run_name>.log})"],
    vars=[("run_name, owner_type, options", "the job", "--"), ("file_a, file_b", "result files of world A and B", "--"),
          ("lear1_run_name", "run of the lear1 owners with the same configuration", "--"), ("command(script)", "command line of world\\_a.py or world\\_b.py", "--"),
          ("process_env", r"environment of the process: the current one plus \code{ENV}", "--"), ("log_file", "open log file", "--")])
add(id="ra_sum", title="summary()", target=("f", "run_all.py", "summary"),
    what=r"Mean over the evaluation days (main: last 100, grid: last 50) of the value of storage, the loss of world B, $w'$ and the battery profit.",
    out=r"\code{results/summary_w48.csv}", called=r"\code{__main__}, \code{--summary}",
    model=r"$V$, $\sum_d\Delta SW_d/\sum_d V_d$")
add(id="ra_main", title="\\_\\_main\\_\\_ (run\\_all)", target=("b", "run_all.py", r'^if __name__ == "__main__"', None),
    what="Command line: summary only, or every job of the scope on a pool of workers, then the summary.",
    inp=r"\code{--scope}, \code{--workers}, \code{--summary}", called="the user")

add(id="ex_args", title="arguments(doc)", target=("b", "m2/experiment.py", r"^MODES = ", r"return ap.parse_args"),
    what=r"Owner types and the options of \code{world_a.py} and \code{world_b.py}: \code{--run-name}, \code{--first-day}, \code{--window}, \code{--storage-mwh}, \code{--n-batteries}, \code{--n-days}, \code{--out}.",
    inp="command line", out=r"\code{a}: mode, run\_name, first\_day, window, storage\_mwh, n\_batteries, n\_days, out", called=r"\code{world_a.py}, \code{world_b.py}")
add(id="ex_exp", title="Experiment (class)", target=("f", "m2/experiment.py", "Experiment"),
    what="The system of one run: all daily cases, the days simulated from $d_0$, the LEAR model and the LEAR window of each battery.",
    inp=r"\code{a} (options)", out=r"\code{cases_all}, \code{cases}, \code{dates}, \code{n_days}, \code{N}, \code{lear}, \code{types}, \code{windows}",
    called=r"\code{world_a.py}, \code{world_b.py}", model=r"owner type $k(e)$, window $W_k$",
    steps=[r"cases of every day (\code{all_cases}); keep those from $d_0$",
           r"LEAR object with demand, renewables and weekday of the simulated days",
           r"types: lear1 $W$ for all; lear3 56/84/112 in turn; persistence and perfect 0"])
add(id="ex_noisy", title="noisy(base, seed, jitter)", target=("f", "m2/experiment.py", "noisy"),
    what=r"A battery's own forecast: the common forecast times $(1+u)$, $u\sim U(-2\%,2\%)$ per hour; in world B plus a $10^{-4}$ jitter that breaks exact ties.",
    inp="common forecast, seed, jitter", out="own forecast (24)", called=r"\code{world_a.py}, \code{world_b.py}, figures, timing",
    model=r"$\hat\lambda_{et}=\hat\lambda^{k(e)}_t(1+u_{et})$")

add(id="wa_setup", title="setup (world A)", target=("b", "world_a.py", r"^a = arguments", r"^ty = "),
    what="Options, the system, the accounting values and capacities of the batteries, and empty histories.",
    out=r"\code{X}, \code{wfix}, \code{smax}, \code{PA}, \code{s0}, \code{ty}",
    vars=[("wfix", "accounting value of each battery", r"$\bar w_e$"), ("PA", r"world A's price history (days $\times$ 24)", r"$\lambda^\star$"),
          ("s0", "energy of each battery at the start of the day", r"$s_{e,0}$"), ("ty", "LEAR window of each owner (perfect: $W$)", r"$W_{k(e)}$")])
add(id="wa_loop", title="day loop (world A)", target=("b", "world_a.py", r"^for k in range", r"^    print\(k"),
    what=r"Each day: forecasts by window, each owner's own forecasts and $w'$, the ISO's SOC programme, the welfare with $\bar w$, and the energy carried to the next day.",
    called="--", model=r"world A, Sections 3.1 and 3.3 of the code map",
    steps=[r"$S_d$ = batteries with today's start energy",
           r"tomorrow $f^2_W$: \code{forecast_next} from day 8 (persistence: none); today $f^1_W$: day 0 $\lambda^{\text{no}}$, persistence $\lambda^\star_{d-1}$, else \code{forecast}",
           r"own forecasts \code{F1}, \code{F2} (\code{noisy}, seeds $[11,k,e]$ and $[13,k,e]$)",
           r"$w'_e$ = \code{end_value}; last day $\bar w_e$",
           r"\code{clear_day(case, s0, wv)}: SOC LP; $\lambda^{\text{no}}$ stored as \code{lam0}",
           r"$SW^A_d = SW - \sum_e (w'_e-\bar w_e)(s_{e,24}-s_{e,0})$, $V_d = SW^A_d - SW^{\text{no}}_d$",
           r"store; $s_{e,0}\leftarrow s_{e,24}$"],
    vars=[("f1, f2", "common forecasts of today / tomorrow, by window", r"$\hat\lambda^W_d,\ \hat\lambda^W_{d+1}$"),
          ("F1, F2", "own forecasts of each battery", r"$f^1_e,\ f^2_e$"), ("wv", "end values sent today", r"$w'_e$"),
          ("r", r"result of \code{clear_day} (and \code{lam0}, \code{SW_w48}, \code{w48})", "--"), ("sT", "energy at midnight", r"$s_{e,24}$")])
add(id="wa_save", title="save (world A)", target=("b", "world_a.py", r"^os.makedirs", None),
    what=r"Writes \code{dk1_bench<suf>.pkl}: \code{info}, \code{bench} (one dict per day), \code{FC}.")

add(id="wb_setup", title="setup (world B)", target=("b", "world_b.py", r"^a = arguments", r"^t0 = time.time"),
    what="Options, the system, world A of the same run, empty price history and results; owners start where the ISO starts.",
    out=r"\code{B}, \code{P}, \code{H}, \code{S0}, \code{SMAX}, \code{W_}",
    vars=[("B", "world A, one dict per day", "--"), ("P", r"world B's price history (days $\times$ 24)", r"$\lambda^B$"),
          ("H", "results, one list entry per day", "--"), ("S0", "start energies in world B", r"$s_{e,0}$")])
add(id="wb_loop1", title="day loop, forecasts and bids (world B)", target=("b", "world_b.py", r"^for d in range", r"^    bl = "),
    what=r"Each day, part 1: common forecasts by type, each owner's own forecasts, its end value $w'$ and its hourly bids.",
    model=r"world B steps 1--2 (plan at the forecast, bid prices)",
    steps=[r"case of the day with $s_{e,0}$ = world B's own end energies",
           r"perfect: today $\lambda^\star_d$; tomorrow LEAR on world A's prices (\code{LA}); persistence: $\lambda^B_{d-1}$ for both",
           r"LEAR types: \code{forecast(P, d, W)} and \code{forecast_next(P, d, W)} on world B's prices",
           r"own forecasts \code{F} (with jitter), \code{F2}; $w'_e$ = \code{end_value} (perfect: from LEAR on world A)",
           r"batteries with \code{w_account} $= w'_e$; \code{hourly_bids}"],
    vars=[("fc, fcn", "common forecasts of today / tomorrow, by type", r"$\hat\lambda^k_d,\ \hat\lambda^k_{d+1}$"),
          ("LA", "world A's prices up to today (perfect owners)", r"$\lambda^\star$"),
          ("F, F2, Fw", r"own forecast of today (bids), of tomorrow, of today for $w'$", r"$\hat\lambda_e,\ f^2_e,\ f^1_e$"),
          ("wv, ESSb", r"end values; batteries with \code{w_account} $=w'_e$ for the bids", r"$w'_e$"),
          ("bl", "bids of every battery (prices and blocks)", r"$u, c, p^0, g^0$")])
add(id="wb_loop2", title="day loop, market and welfare (world B)", target=("b", "world_b.py", r"# ---- 3. market", r"open\(os.path.join\(a.out, f\"dk1_\{MODE\}"),
    what=r"Each day, part 2: hourly market and real time (\code{evaluate}), profits, welfare and loss against world A, results; saved every 20 days.",
    model=r"world B steps 3--5", steps=[r"\code{evaluate}: 24 hourly clearings, repair, redispatch; $\lambda^B_d$ into \code{P}",
           r"profit of each battery minus $\bar w_e s_{e,0}$", r"$SW^B_d = SW - \sum_e \bar w_e s_{e,0}$; $\Delta SW_d = SW^A_d - SW^B_d$",
           r"store in \code{H}; $s_{e,0}\leftarrow s_{e,24}$; save every 20 days and at the end"],
    vars=[("out, da, w", r"result of \code{evaluate}, its day-ahead part, its welfare", r"$\lambda^B$"), ("pr", "profit of each battery", "--"),
          ("SWd", r"world B's welfare minus $\sum_e\bar w_e s_{e,0}$", r"$SW^B_d$")])

# ============================================================ Part II: the library
add(id="m2_const", title="constants (m2)", target=("b", "m2/__init__.py", r"^T, DT = ", r"^DELTA = "),
    what="Constants shared by all modules.", out=r"\code{T}, \code{DT}, \code{VOLL}, \code{PSI}, \code{ERR}, \code{DELTA}",
    called="every module", model=r"$T$, VOLL, $\psi$, $\delta$")
add(id="sy_set", title="settings (system)", target=("b", "m2/system.py", r"^# DK1 hourly settlement", r"^COST_FIRST_MW, COST_LAST_MW"),
    what="Location of the data file and the thermal supply curve.", inp=r"environment variable \code{M2_DATA}",
    out=r"\code{DK1_CSV_PATH}, \code{THERMAL_CAPACITY_MW}, \code{N_THERMAL_BLOCKS}, \code{COST_FIRST_MW}, \code{COST_LAST_MW}",
    model=r"$K$, $c_j$", steps=[r"\code{DK1_CSV_PATH} = \code{Data/dk1/...csv} of the repository (or \code{M2_DATA})",
                                 r"$K=210$ MW; 100 blocks; marginal cost from 35 to 65 EUR/MWh"])
add(id="sy_load", title="load\\_daily\\_profiles()", target=("f", "m2/system.py", "load_daily_profiles"),
    what=r"Reads the DK1 csv, builds demand (gross consumption) and renewables (wind + solar), scales both by $k = 200/\bar D$ and forces 24 hours per day (daylight-saving days).",
    inp="csv", out=r"\code{days} = list of (date, demand, renewables); \code{scale}", called=r"\code{all_cases}, figures",
    model=r"$D_{d,t}$, $R_{d,t}$",
    steps=[r"read the csv; \code{demand} = gross consumption, \code{renewables} = wind + solar", r"$k = 200/\bar D$",
           r"for every day: $D_{d,t}=kD$, $R_{d,t}=kR$, averaged by hour of day and filled to exactly 24 hours"],
    vars=[("raw", "hourly table read from the csv", "--"), ("demand, renewables", "hourly series of the whole period", r"$D, R$"),
          ("scale", "scaling factor", "$k$"), ("day_hours, day_24h", "the hours of one day; the same day with 24 values", "--")])
add(id="sy_fleet", title="build\\_fleet(thermal\\_mw, n\\_batteries, seed, total\\_mwh, duration\\_h, wear\\_range)",
    target=("f", "m2/system.py", "build_fleet"),
    what="Thermal blocks and batteries: 100 equal blocks with costs from 35.15 to 64.85 EUR/MWh; batteries of equal size and 2 hours, with random efficiencies, wear and accounting value.",
    inp=r"$K$, $N$, seed, total storage", out=r"\code{block_mw}, \code{block_cost}, \code{ess}", called=r"\code{all_cases}, figures",
    model=r"$\bar q_j$, $c_j$; $a_e, b_e, \varepsilon_e, \zeta_e, \bar s_e, \bar p_e, \bar g_e, \bar w_e$",
    steps=[r"100 blocks of $K/100$ MW, costs $c_j = 35 + 30\,(j-\tfrac12)/100$ EUR/MWh",
           r"$\bar s = E/N$, $\bar p=\bar g=\bar s/2$",
           r"for $e=1..N$: $a_e\sim U(0.86,0.94)$, $b_e\sim U(1,1.06)$, $\bar w_e\sim U(35,45)$, $\varepsilon_e=\zeta_e\sim U(0.5,5)$, $\gamma_e=1$ (draws in this order)"],
    vars=[("rng", "random generator (seed 1, second child)", "--"), ("block_mw, block_cost", "thermal blocks", r"$\bar q_j,\ c_j$"),
          ("battery_mwh", "energy of each battery", r"$\bar s_e$"), ("eta_charge, inv_eta_discharge", "efficiency factors drawn", r"$a_e,\ b_e$"),
          ("w_account, wear", "accounting value; wear cost", r"$\bar w_e$; $\varepsilon_e=\zeta_e$")])
add(id="sy_case", title="day\\_case(demand\\_d, renewables\\_d, block\\_mw, block\\_cost, ess, name)", target=("f", "m2/system.py", "day_case"),
    what="The case of one day: renewables (free, capacity = what is available), then the 100 thermal blocks, the demand and a copy of the batteries. Ramp limits are set so high that they never bind.",
    out="case (dict)", called=r"\code{all_cases}", model=r"$D_t$, $R_t$, $(c_j,\bar q_j)$")
add(id="sy_all", title="all\\_cases(n\\_batteries, total\\_mwh, seed)", target=("f", "m2/system.py", "all_cases"),
    what="One case per day and the common data.", inp=r"$N$, $E$ (default 8 MWh per battery)",
    out=r"\code{cases}; \code{info} = scale, thermal\_mw, block\_mw, block\_cost, dates", called=r"\code{Experiment}, figures, timing")

add(id="sd_lp", title="\\_LP (class)", target=("f", "m2/soc_design.py", "_LP"),
    what="Helper to build a sparse LP row by row: variables named by keys (\\code{add_var}), rows as lists of (key, coefficient) (\\code{eq}, \\code{le}), assembled with \\code{sparse}.",
    called=r"\code{solve}")
add(id="sd_solve", title="solve(case)", target=("f", "m2/soc_design.py", "solve"),
    what="Builds and solves the SOC programme of one day (single bus). The rows keep the order of the LP that produced the stored results, so the solver returns the same vertex.",
    inp="case (batteries with \\code{soc_start}, \\code{w_account})", out="scipy result, column of every variable key (gen, angle, charge, discharge, soc)", called=r"\code{prices_without_storage}, \code{clear_day}, timing",
    model=r"$\min \sum_t\Delta t[\sum_j c_j q_{jt} + \sum_e(\varepsilon_e p_{et}+\zeta_e g_{et})] - \sum_e w_e s_{eT}$",
    steps=[r"variables: blocks $q$, bus angle, then $p, g, s$ of every battery",
           r"costs and bounds; $-w_e$ on $s_{eT}$", r"balance of every hour (its dual is the price)",
           r"bus angle $=0$ and generator ramps (never binding)",
           r"SOC: $s_t=\gamma s_{t-1}+\Delta t\,\alpha p_t-\Delta t\,\beta g_t$; $\gamma s_{t-1}+\Delta t\,\alpha p_t\le\bar s$; $\gamma s_{t-1}-\Delta t\,\beta g_t\ge\underline s$",
           r"HiGHS"])
add(id="sd_prices", title="prices(res, case)", target=("f", "m2/soc_design.py", "prices"),
    what="Prices = minus the duals of the first $T$ equality rows (the balances).", model=r"$\lambda^\star_t$")
add(id="sd_shed", title="with\\_shedding(case, voll)", target=("f", "m2/soc_design.py", "with_shedding"),
    what="Copy of the case with a load-shedding block at VOLL of twice the peak demand.", model=r"$x_t$ at VOLL")
add(id="sd_nostor", title="prices\\_without\\_storage(case)", target=("f", "m2/soc_design.py", "prices_without_storage"),
    what="Prices of the day without batteries (forecast of day 0, stored as \\code{lam0}).", model=r"$\lambda^{\text{no}}_t$")
add(id="sd_clear", title="clear\\_day(case, soc\\_start, w\\_end)", target=("f", "m2/soc_design.py", "clear_day"),
    what=r"World A on one day: battery $e$ starts with \code{soc_start[e]} and values the energy left at midnight at \code{w_end[e]} (the $w'$ it sent); also the LP without storage.",
    inp="case, start energies, end values", out=r"\code{lam}, \code{SW}, \code{V}, \code{SWno}, \code{p}, \code{g}, \code{s}, \code{shed}, \code{s0}",
    called=r"\code{world_a.py}", model=r"$\lambda^\star$, $p^\star, g^\star, s^\star$, $SW$",
    steps=[r"copy with the start energies and end values; add the shedding block; \code{solve}",
           r"schedules $p, g, s$ and the load shed from the solution", r"$SW = -(\text{cost} + \sum_e w'_e\gamma_e^T s_{e,0})$; $SW^{\text{no}}$: the same LP without the batteries"])

add(id="ow_self", title="self\\_schedule(bat, prices, T, dt)", target=("f", "m2/owner.py", "self_schedule"),
    what="The battery's optimal plan as a price taker at prices $\\lambda$ (its own forecast).",
    inp="battery, prices, horizon", out=r"scipy result ($x=[p, g, s]$), cost vector", called=r"\code{end_value}, \code{_bid}",
    model=r"$\min\sum_t\Delta t[(\varepsilon+\lambda_t)p_t+(\zeta-\lambda_t)g_t]-w s_T$ s.t. SOC rows",
    steps=[r"costs $\Delta t(\varepsilon+\lambda_t)$ on $p_t$, $\Delta t(\zeta-\lambda_t)$ on $g_t$, $-w$ on $s_T$",
           r"each hour: SOC dynamics, upper and lower limits within the hour", r"bounds $0\le p\le\bar p$, $0\le g\le\bar g$; HiGHS"])
add(id="ow_end", title="end\\_value(bat, forecast\\_today, forecast\\_tomorrow)", target=("f", "m2/owner.py", "end_value"),
    what=r"$w'$ of a battery from its forecasts of today and tomorrow: the middle of the values of one MWh more and one MWh less at midnight in its 48-hour plan.",
    inp=r"battery, $f^1$, $f^2$", out=r"$w'$", called=r"\code{world_a.py}, \code{world_b.py}, timing",
    model=r"$w'=\tfrac12(w^++w^-)$", steps=[r"energy at hour 48 worth 0; 48-hour plan at $(f^1,f^2)$; if it fails, $w'=\bar w$",
           r"$s_{24}$ = planned energy at midnight; $\delta = 1\%\ \bar s$", r"$C(x)$ = cost of tomorrow's 24-hour plan from $x$ MWh",
           r"$w^+=(C(s_{24})-C(s_{24}+\delta))/\delta$, $w^-=(C(s_{24}-\delta)-C(s_{24}))/\delta$ (times $\gamma$)",
           r"$w'=\mathrm{clip}(\tfrac12(w^++w^-),0,\mathrm{VOLL})$"],
    vars=[("w_fixed", "accounting value (returned if the LP fails)", r"$\bar w$"), ("s24", "planned energy at midnight", "$s_{24}$"),
          ("step", "one more / less energy", r"$\delta$"), ("cost_tomorrow(x0)", "cost of tomorrow from $x_0$", "$C(x_0)$"),
          ("w_plus, w_minus", "value of one MWh more / less", r"$w^+,\ w^-$")])
add(id="ow_poly", title="\\_polyhedron(bat, prices, p, g, s, T, dt)", target=("f", "m2/owner.py", "_polyhedron"),
    what="Prop. 5 of the note: the multipliers $(\\pi,\\nu^\\uparrow,\\nu^\\downarrow)$ that make the plan optimal at the prices.",
    out="rows and bounds of the polyhedron; hours where the limits bind (\\code{upper_binds}, \\code{lower_binds})", called=r"\code{_bid}",
    model=r"$\pi_T=w$, $\pi_t=\gamma(\pi_{t+1}-\nu^\uparrow_{t+1}+\nu^\downarrow_{t+1})$; $u_t\lessgtr\lambda_t$, $c_t\lessgtr\lambda_t$",
    steps=[r"\code{upper_binds}, \code{lower_binds}: hours where the upper / lower SOC limit binds (within \code{ON_LIMIT} $=10^{-6}$)", r"$\pi_T=w$ and the backward recursion of $\pi$",
           r"$\nu^\uparrow_t>0$ only where the upper limit binds, $\nu^\downarrow_t>0$ only where the lower one binds",
           r"each hour: no / full / partial charge gives $u_t\le$, $\ge$, $=\lambda_t$; likewise $c_t$ for discharge"])
add(id="ow_range", title="\\_pi\\_range(poly, T, tol)", target=("f", "m2/owner.py", "_pi_range"),
    what=r"Range $[\underline\pi_t,\bar\pi_t]$ of every $\pi_t$ over the polyhedron ($2T$ LPs). If it is infeasible only by solver tolerance, the rows are widened by $10^{-5}$.",
    called=r"\code{_prelimit}")
add(id="ow_pre", title="\\_prelimit(poly, gamma, T)", target=("f", "m2/owner.py", "_prelimit"),
    what="The pre-limit vertex of the polyhedron.", called=r"\code{_bid}",
    model=r"$\pi_1=\bar\pi_1$, $\pi_t=\mathrm{clip}(\pi_{t-1}/\gamma,\underline\pi_t,\bar\pi_t)$; jumps taken by $\nu^\uparrow$ or $\nu^\downarrow$")
add(id="ow_bid", title="\\_bid(bat, forecast)", target=("f", "m2/owner.py", "_bid"),
    what="Plan at the forecast, then the bid prices from the pre-limit multipliers.", out=r"\code{u}, \code{c}, \code{p0}, \code{g0}",
    called=r"\code{hourly_bids}", model=r"$u_t=\alpha(\pi_t-\nu^\uparrow_t)-\varepsilon$, $c_t=\zeta+\beta(\pi_t+\nu^\downarrow_t)$")
add(id="ow_hb", title="hourly\\_bids(bat, forecast, e, d)", target=("f", "m2/owner.py", "hourly_bids"),
    what=r"The bid of battery $e$ on day $d$: one block per hour and direction with the planned quantity, $\delta$ more attractive than its price; retries with a $10^{-3}$ jitter if the multipliers cannot be found.",
    out=r"(\code{u, c, p0, g0}), blocks", called=r"\code{world_b.py}, \code{offers.rebuild}, timing",
    model=r"charge $p^0_t$ at $u_t+\delta$; discharge $g^0_t$ at $c_t-\delta$")

add(id="le_fit", title="\\_fit\\_hour(X\\_train, y\\_train, x\\_target)", target=("f", "m2/lear.py", "_fit_hour"),
    what="LASSO of one delivery hour, penalty by 5-fold cross-validation over 20 values; prediction at the inputs of the day.",
    called=r"\code{Lear._fit_predict}", model=r"$\min\frac1{2n}\sum_j(\tilde p_{j,h}-\beta_{0h}-\beta_h^\top x_j)^2+\alpha_h\|\beta_h\|_1$")
add(id="le_in", title="Lear: inputs", target=("b", "m2/lear.py", r"^class Lear", r"np.eye\(7\)\[self.weekday\[n\]\]"),
    what="The object keeps demand, renewables and weekday of the simulated days; \\code{_inputs_today} and \\code{_inputs_tomorrow} build the 129 inputs of a target day.",
    model=r"$x_d=(\tilde p_{d-1},\tilde p_{d-2},\tilde p_{d-7},\min/\max\tilde p_{d-1},D_d,R_d,\text{weekday}_d)$; tomorrow: $\tilde p_{d-6}$ and day $d+1$")
add(id="le_fp", title="Lear.\\_fit\\_predict(P, d, W, train\\_days, inputs\\_of, targets)", target=("f", "m2/lear.py", "Lear._fit_predict"),
    what="Fits the 24 hourly models on the training days and predicts day $d$.", called=r"\code{forecast}, \code{forecast_next}",
    steps=[r"median $m$ and MAD of the window; $\tilde p=\mathrm{asinh}((p-m)/\mathrm{MAD})$",
           r"inputs of the training days and of day $d$, standardised", r"one LASSO per hour (\code{_fit_hour})",
           r"$\hat\lambda=\mathrm{clip}(m+\mathrm{MAD}\sinh(\hat y),0,\mathrm{VOLL})$"])
add(id="le_fc", title="Lear.forecast(P, d, W)", target=("f", "m2/lear.py", "Lear.forecast"),
    what="Today's prices from the history $P[{:}d]$, window $W$ days; fewer than \code{MIN_TRAIN_DAYS} $=14$ training days: yesterday's prices.",
    called=r"\code{world_a.py}, \code{world_b.py}")
add(id="le_fn", title="Lear.forecast\\_next(P, d, W)", target=("f", "m2/lear.py", "Lear.forecast_next"),
    what="Tomorrow's prices made on day $d$ (direct model: targets $j+1$ with inputs known on day $j$).",
    called=r"\code{world_a.py}, \code{world_b.py}")

add(id="hm_hour", title="\\_clear\\_hour(case, t, blocks, voll)", target=("f", "m2/hourly_market.py", "_clear_hour"),
    what="Merit order of one hour: generator blocks, the batteries' charge bids (demand) and discharge offers (supply), shedding at VOLL.",
    out="price, blocks, charge and discharge of each battery, shedding", called=r"\code{clear_day}",
    model=r"$\min\sum_j c_jq_j+\mathrm{VOLL}\,x+\sum_e c_{et}g_e-\sum_e u_{et}p_e$ s.t. balance $[\lambda^B_t]$")
add(id="hm_day", title="clear\\_day(case, blocks, voll)", target=("f", "m2/hourly_market.py", "clear_day"),
    what="Day-ahead result: every hour on its own (no link between hours).", called=r"\code{evaluate}, timing")
add(id="hm_rep", title="repair(bat, p\\_da, g\\_da)", target=("f", "m2/hourly_market.py", "repair"),
    what="Real time: the SOC-feasible schedule closest (L1) to what the battery sold, and the MWh it cannot deliver.",
    called=r"\code{evaluate}", model=r"$\min\sum_t|p_t-p^{DA}_t|+|g_t-g^{DA}_t|$ s.t. SOC rows")
add(id="hm_red", title="\\_redispatch(case, t, q\\_da, need, psi, voll)", target=("f", "m2/hourly_market.py", "_redispatch"),
    what=r"Generators move from their day-ahead output at their cost $\pm\psi$ to cover what the batteries really do; shortfall shed at VOLL, surplus of battery injection spilled.",
    called=r"\code{evaluate}")
add(id="hm_eval", title="evaluate(case, blocks, psi, voll)", target=("f", "m2/hourly_market.py", "evaluate"),
    what="Day ahead, real time and realised welfare of one day (batteries at their true data).",
    out=r"\code{da}, \code{p_rt}, \code{g_rt}, \code{s_rt}, \code{shed_rt}, \code{welfare}, \code{spill}, \code{undeliverable}",
    called=r"\code{world_b.py}", model=r"$SW=-(\text{gen}+\psi\cdot\text{moved}+\mathrm{VOLL}\cdot\text{shed}+\text{wear})+\sum_e\bar w_e s_{eT}$",
    steps=[r"\code{clear_day}; \code{repair} each battery", r"each hour \code{_redispatch}", r"welfare components and $SW$"])
add(id="hm_prof", title="profit(bat, p\\_da, g\\_da, p\\_rt, g\\_rt, s\\_T, lam, psi)", target=("f", "m2/hourly_market.py", "profit"),
    what=r"Battery profit: day-ahead price $\times$ what it did, minus $\psi\times$ deviation, wear, plus $\bar w\times$ energy kept.",
    called=r"\code{world_b.py}")

add(id="go_build", title="build(D, R, block\\_mw, block\\_cost, batteries, dt, voll)", target=("f", "m2/global_opt.py", "build"),
    what="LP data of the global optimum over the $H$ hours of the period, built with numpy (no row-by-row builder). Batteries start empty; no end value; no bus angle or ramps.",
    out=r"\code{cost}, \code{A_eq}, \code{b_eq}, \code{A_ub}, \code{b_ub}, \code{bounds}, column functions \code{col_q}, \code{col_p}, \code{col_g}, \code{col_s}", called=r"\code{solve}",
    model=r"$\min \sum_t\Delta t[\sum_j c_j q_{jt} + \sum_e(\varepsilon_e p_{et}+\zeta_e g_{et})]$",
    steps=[r"columns: $x=[q\ (\text{blocks}\times H),\ p,\ g,\ s\ (N\times H\text{ each})]$; \code{Q} = number of block columns",
           r"costs and bounds by blocks of $H$ columns at once",
           r"equalities: $H$ balance rows $[\lambda_t]$, then $N\times H$ dynamics rows $[\pi_{et}]$",
           r"inequalities: upper and lower energy limit within the hour"],
    vars=[("H, N", "hours of the period, batteries", "--"), ("n_blocks", "renewables + thermal blocks + shedding", "--"),
          ("Q", "number of generation-block columns", r"$n_{\text{blocks}}\cdot H$"), ("col_q(j), col_p(e), ...", "the $H$ columns of a variable", "--")])
add(id="go_solve", title="solve(D, R, block\\_mw, block\\_cost, batteries, dt, voll, method)", target=("f", "m2/global_opt.py", "solve"),
    what="Solves the global optimum (dual simplex: about four times faster than interior point here) and the same LP without storage; prepares the start energy and end value of every single day.",
    out=r"\code{lam}, \code{pi}, \code{p}, \code{g}, \code{s}, \code{cost_by_hour}, \code{SW}, \code{SWno}, \code{V}, \code{soc_start}, \code{w_end}",
    called=r"\code{tests/check_global_opt.py}; the AE track", model=r"$\lambda_t$, $\pi_{et}$; $s_{e,0}^{(d)}=s_{e,24d-1}$, $w'^{(d)}_e=\pi_{e,24d+23}$",
    steps=[r"\code{linprog(method='highs-ds')}", r"$\lambda$ = duals of the balance rows; $\pi$ = minus the duals of the dynamics rows",
           r"$SW^{\text{no}}$ from the LP without batteries; $V = SW - SW^{\text{no}}$",
           r"per day: \code{soc_start} (energy at the end of the previous day), \code{w_end} ($\pi$ at midnight)"])
add(id="ts_glob", title="check\\_global\\_opt (script)", target=("b", "tests/check_global_opt.py", r"^n_days = ", None),
    what="Global optimum on the first days, then every day alone with the global start energy and $w'=\\pi$: each day's optimal value must equal the global solution evaluated in that day's problem. Prices are compared, quantities are not (with $w'=\\pi$ the end energy is not unique).")

add(id="ae0", title="ae0\\_day(G, d)", target=("f", "m2/ae.py", "ae0_day"),
    what="AE0: the global optimum cut to day $d$ (not solved again), with the AE welfare of the day and the welfare without storage.",
    called=r"\code{ae.py}", model=r"$SW_d=-\text{cost}_d+\sum_e w^{\text{end}}_{e,d}s_{e,\text{end}}-\sum_e w^{\text{start}}_{e,d}s_{e,\text{start}}$")
add(id="aeb", title="world\\_b\\_day(case, G, d, forecasts)", target=("f", "m2/ae.py", "world_b_day"),
    what="World B on day $d$ alone: global start energy, $w'=\\pi$ at midnight, bids from each battery's forecast, hourly market and real time; welfare with the same measure as AE0.",
    called=r"\code{ae.py}", steps=[r"batteries: \code{soc_start} and \code{w_account} $=\pi$ of the global optimum",
           r"\code{hourly_bids} for every battery; \code{evaluate}", r"$SW$ minus the value of the inherited energy at $w^{\text{start}}$"])
add(id="ae_script", title="ae.py (script)", target=("b", "ae.py", r"^GLOBAL = ", None),
    what="AE track of one configuration: reads its global optimum, solves every day of world B on its own (in parallel), and stores AE0 and world B per day. Mode ae2: perfect prices $\\lambda^\\star\\times(1\\pm2\\%)$.")
add(id="go_script", title="global\\_optimum.py (script)", target=("b", "global_optimum.py", r"^cases, info = ", None),
    what="Global optimum of one configuration (same options as the runs); saves \\code{dk1_global<run_name>.pkl} with the configuration, for \\code{ae.py}.")

# ============================================================ Part III: figures, timing and test
add(id="fg_common", title="common.py", target=("b", "figures/common.py", r"^import os", None),
    what=r"Paths (\code{M2_RESULTS}, \code{M2_FIGS}), the day shown in Figs.\ 6 and 11, the grid, run names and loaders.")
add(id="fg_rebuild", title="rebuild(mode, run, d0, day, E, N)", target=("f", "figures/offers.py", "rebuild"),
    what=r"Offer prices of one day, rebuilt exactly as \code{world_b.py} built them (stored forecasts, start energy, $w'$, seeds) and checked against the stored quantities.",
    called=r"\code{offers}")
add(id="fg_offers", title="offers(run)", target=("f", "figures/offers.py", "offers"),
    what=r"Offer prices of 5 March 2025 for a run, rebuilt once and cached in \code{results/offer_prices.pkl}.")
add(id="fg_med", title="\\_median\\_where, \\_style (offers)", target=("b", "figures/offers.py", r"^def _median_where", r"b.tick_params\(axis=\"y\", labelsize=8\)$"),
    what="Small helpers of the price panels.")
add(id="fg_own", title="owners(b, o, ymax, legend)", target=("f", "figures/offers.py", "owners"),
    what="Price panel under an owner panel: cleared price, mean forecast and median offer prices.")
add(id="fg_iso", title="iso(b, lam\\_star, ymax, legend)", target=("f", "figures/offers.py", "iso"),
    what="Price panel under the ISO panel: optimal price.")
add(id="fg_sys", title="system(b, day, legend, K)", target=("f", "figures/offers.py", "system"),
    what="Demand, renewables and the thermal capacity coloured by marginal cost, for one day.")
add(id="tm_clear", title="time\\_clearing (script)", target=("b", "timing/time_clearing.py", r"^LOG = \[\]", None),
    what=r"Solver time of the SOC LP, of the 24 hourly LPs and of the owners' steps, for $N=1\dots200$ (rebuilt from the grid runs; the hourly prices must equal the stored ones).",
    out=r"\code{results/clearing_times.pkl}")
add(id="tm_lear", title="time\\_lear (script)", target=("b", "timing/time_lear.py", r"^cases, info = ", None),
    what="Time of one LEAR forecast of today and of tomorrow ($W=84$).")
add(id="ts_run", title="run(tmp, suf, mode, args, days, stored)", target=("f", "tests/test_reproduce.py", "run"),
    what="Reruns the first days of one run into a temporary folder (perfect: copies the stored world A).")
add(id="ts_diff", title="diff(x, y)", target=("f", "tests/test_reproduce.py", "diff"),
    what="Largest absolute difference between two numbers, arrays or dicts of them.")
add(id="ts_cmp", title="compare(tmp, suf, mode, days, stored, d0)", target=("f", "tests/test_reproduce.py", "compare"),
    what="Largest difference in world A (all fields) and in world B (by field) over the days rerun.")
add(id="ts_main", title="\\_\\_main\\_\\_ (test)", target=("b", "tests/test_reproduce.py", r'^if __name__ == "__main__"', None),
    what=r"Reruns 2 grid runs (and with \code{--main} the persistence and lear3 main runs) and reports identical / within $10^{-6}$ / differences.")

BY_ID = {e["id"]: e for e in E}
ENTRIES = E

PARTS = [
    ("Running the experiments", [
        (r"Launcher: \code{run_all.py}", ["ra_set", "ra_jobs", "ra_fin", "ra_run", "ra_sum", "ra_main"]),
        (r"Options of a run: \code{m2/experiment.py}", ["ex_args", "ex_exp", "ex_noisy"]),
        (r"World A, the loop over the days: \code{world_a.py} (calls \code{soc_design.clear_day})", ["wa_setup", "wa_loop", "wa_save"]),
        (r"World B, the loop over the days: \code{world_b.py} (calls \code{owner} and \code{hourly_market})", ["wb_setup", "wb_loop1", "wb_loop2"]),
        (r"Global optimum and AE track: \code{global_optimum.py}, \code{ae.py}", ["go_script", "ae_script"])]),
    (r"The library \code{Code/m2}", [
        (r"Constants and the test system: \code{m2/__init__.py}, \code{m2/system.py}", ["m2_const", "sy_set", "sy_load", "sy_fleet", "sy_case", "sy_all"]),
        (r"The ISO's SOC programme of one day: \code{m2/soc_design.py}", ["sd_lp", "sd_solve", "sd_prices", "sd_shed", "sd_nostor", "sd_clear"]),
        (r"The battery owner: \code{m2/owner.py}", ["ow_self", "ow_end", "ow_poly", "ow_range", "ow_pre", "ow_bid", "ow_hb"]),
        (r"LEAR forecasts: \code{m2/lear.py}", ["le_fit", "le_in", "le_fp", "le_fc", "le_fn"]),
        (r"The hourly market of one day: \code{m2/hourly_market.py}", ["hm_hour", "hm_day", "hm_rep", "hm_red", "hm_eval", "hm_prof"]),
        (r"The global optimum over the whole period: \code{m2/global_opt.py}", ["go_build", "go_solve"]),
        (r"The AE track, single days: \code{m2/ae.py}", ["ae0", "aeb"])]),
    ("Figures, timing and test", [
        (r"Offer prices of the figures: \code{figures/common.py}, \code{figures/offers.py}", ["fg_common", "fg_rebuild", "fg_offers", "fg_med", "fg_own", "fg_iso", "fg_sys"]),
        (r"Computation times: \code{timing/}", ["tm_clear", "tm_lear"]),
        (r"Reproduction test: \code{tests/test_reproduce.py}", ["ts_run", "ts_diff", "ts_cmp", "ts_main"]),
        (r"Check of the global optimum: \code{tests/check_global_opt.py}", ["ts_glob"])]),
]
