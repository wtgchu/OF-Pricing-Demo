"""Intra-Asia freight pricing and capacity analytics demonstration."""
from pathlib import Path
import base64
import io
import zipfile
import pandas as pd
import numpy as np
import streamlit as st
from pricing_model import quote, lookup_tariff, validate_pricing_tables, TERMS, STRUCTURES
from pricing_reference import historical_of_reference, capacity_reference_of
from research_validation import generate_events, evaluate_policies
from quote_choice import SUPPORTED_SYNTHETIC_MARKETS, generate_quotes, train_and_validate, recommend_of
from price_volume import train_market, scenario_curve
from demand_price import generate_panel, fit_dpf, optimize_dpf_voyage
from dynamic_revenue import Scenario as DynamicScenario, historical_pool, evaluate as evaluate_dynamic, calibrate_remaining_demand
from arrival_calibration import calibrate_pickup_curve, backtest_pickup
from seasonal_forecast import predict as seasonal_predict, backtest as seasonal_backtest, season_group
from forecast_pricing_advisory import advise as forecast_price_advise
from multileg_quote import evaluate_quote as evaluate_multileg_quote
from decision_bridge import forecast_voyage, optimize_capacity, quote_opportunity_test, forecast_pod_scenarios, compare_forecast_allocation, backtest_pod_share, build_rotation_paths, simulate_pod_allocation, validate_pod_models, forecast_pod_selected, advisory_gate, TEU_FACTORS
from engine import REQUIRED,validate,price,booking_forecast,backtest_booking,lifting_forecast,allocate,protect,simulate,allocation_baseline,compare_protection_policies,estimate_high_mc_proxy,empirical_protection,simulate_from_samples,allocate_multileg,rate_structure_quote,RATE_STRUCTURES,CHARGE_CODES

st.set_page_config(page_title='Ocean Freight Pricing & Analytics',page_icon='🚢',layout='wide',initial_sidebar_state='collapsed')
st.markdown('''<style>

:root{--ink:#19334a;--navy:#112e45;--muted:#708395;--line:#e4ebf0;--teal:#008d7d;--blue:#2875a6;--amber:#b77b29;--canvas:#f7f9fb}
html,body,.stApp,[class*="css"]{font-family:system-ui,-apple-system,'Segoe UI',sans-serif!important;color:var(--ink)!important}
.stApp{background:var(--canvas)!important}
.block-container{max-width:1240px!important;padding:2.1rem 2.8rem 5rem!important}
[data-testid="stHeader"]{background:transparent!important}
.brand{position:relative;overflow:hidden;background:linear-gradient(113deg,#0d2a40 0%,#164760 66%,#1d6575 100%);border:1px solid rgba(255,255,255,.12);border-radius:16px;padding:25px 34px 26px;margin:0 0 14px;box-shadow:0 14px 35px rgba(15,45,66,.12)}
.brand:after{content:'';position:absolute;width:270px;height:270px;right:-75px;top:-125px;border:1px solid rgba(195,231,236,.17);border-radius:50%;box-shadow:0 0 0 48px rgba(196,229,238,.035),0 0 0 105px rgba(196,229,238,.028)}
.brand h1{position:relative;z-index:1;font:800 clamp(26px,3vw,37px)/1.17 system-ui,-apple-system,'Segoe UI',sans-serif;color:#fff!important;letter-spacing:-.045em;margin:0 0 9px}
.brand p{position:relative;z-index:1;font-size:11px;font-weight:600;letter-spacing:.12em;color:#c7e2e8!important;margin:0}
.brand-eyebrow{position:relative;z-index:1;color:#7fdfcf;font:800 10px system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:.19em;margin-bottom:11px}
.section{font:800 10px system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:.15em;text-transform:uppercase;color:#2b688b;margin:24px 0 13px}
.section::before{content:'';display:inline-block;width:17px;height:2px;background:#00a391;vertical-align:middle;margin-right:9px}
[data-testid="stTabs"] [data-baseweb="tab-list"]{gap:7px!important;border-bottom:1px solid #dfe8ed!important;padding:0 0 7px!important}
[data-testid="stTabs"] button[role="tab"]{font:700 15px system-ui,-apple-system,'Segoe UI',sans-serif!important;color:#63778a!important;padding:11px 15px!important;border-radius:8px!important;background:transparent!important}
[data-testid="stTabs"] button[role="tab"][aria-selected="true"]{color:#116e78!important;background:#e8f3f3!important}
[data-testid="stTabs"] [data-baseweb="tab-highlight"]{background:#008d7d!important;height:2px!important}
[data-testid="stSelectbox"] label p,[data-testid="stNumberInput"] label p,[data-testid="stCheckbox"] label p{font:700 12px system-ui,-apple-system,'Segoe UI',sans-serif!important;color:#506679!important}
[data-testid="stSelectbox"] [data-baseweb="select"]>div,[data-testid="stNumberInput"] [data-baseweb="input"],[data-testid="stTextInput"] [data-baseweb="input"]{border:1px solid #dbe5eb!important;border-radius:9px!important;background:#fff!important;min-height:45px!important;box-shadow:0 1px 3px rgba(21,58,78,.025)!important}
[data-testid="stSelectbox"] [data-baseweb="select"]>div:focus-within,[data-testid="stNumberInput"] [data-baseweb="input"]:focus-within{border-color:#39a49a!important;box-shadow:0 0 0 3px rgba(0,141,125,.09)!important}
[data-testid="stToggle"] label p{font-size:12px!important;color:#4e6578!important}
[data-testid="stExpander"]{background:#fff!important;border:1px solid #e0e9ef!important;border-radius:10px!important;box-shadow:0 2px 10px rgba(20,55,76,.025)}
[data-testid="stExpander"] summary p{font-size:12px!important;font-weight:650!important;color:#476178!important}
[data-testid="stMetric"]{border:1px solid #e2eaf0;border-radius:11px;padding:16px 18px;background:#fff;box-shadow:0 3px 14px rgba(18,52,78,.03)}
[data-testid="stMetricLabel"] p{font-size:11px!important;font-weight:650!important;color:#698091!important}
[data-testid="stMetricValue"]{font-family:system-ui,-apple-system,'Segoe UI',sans-serif!important;font-weight:750!important;color:#173d57!important}
[data-testid="stSidebar"]{background:#f2f6f8!important}
[data-testid="stDataFrame"]{border:1px solid #e1e9ef!important;border-radius:9px!important;overflow:hidden}
.p-intro{display:flex;align-items:center;justify-content:space-between;gap:12px;margin:12px 0 22px}
.p-intro h2{font:800 21px system-ui,-apple-system,'Segoe UI',sans-serif;color:#18374e;letter-spacing:-.04em;margin:0}
.p-intro p{color:#81919f;font-size:12px;margin:4px 0 0}
.p-pill{background:#e7f5f1;border:1px solid #c9e8dd;color:#187e70;border-radius:99px;padding:7px 12px;font:800 10px system-ui,-apple-system,'Segoe UI',sans-serif;white-space:nowrap}
.p-context{display:flex;flex-wrap:wrap;gap:7px;margin:1px 0 18px}
.p-context span{font:650 11px system-ui,-apple-system,'Segoe UI',sans-serif;color:#4f6b80;border:1px solid #e0e8ee;background:#fff;border-radius:6px;padding:6px 10px}
.p-cards{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:13px;margin:0 0 18px}
.p-card{background:#fff;border:1px solid #e1e9ee;border-radius:12px;box-shadow:0 4px 17px rgba(16,50,75,.035);padding:20px 19px 17px;min-height:151px;display:flex;flex-direction:column;justify-content:space-between;position:relative;overflow:hidden}
.p-card:before{content:'';position:absolute;top:0;left:0;right:0;height:3px;background:#148f80}
.p-card.blue:before{background:#2b78a9}.p-card.amber:before{background:#d29c52}.p-card.slate:before{background:#8597a7}
.p-card.recommended{border-color:#b8ddd5;background:#f8fcfb}
.p-card.recommended:before{background:#087e73}
.p-card-label{font:800 10px system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:.07em;text-transform:uppercase;color:#647b8d;line-height:1.5}
.p-card-value{font:800 clamp(19px,2vw,27px) system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:-.045em;color:#087c71;white-space:nowrap;margin:12px 0 9px;font-variant-numeric:tabular-nums}
.p-card.blue .p-card-value{color:#246d9d}.p-card.amber .p-card-value{color:#a66d23}.p-card.slate .p-card-value{color:#37566d}
.p-card-foot{font-size:11px;color:#8a9ba9;line-height:1.45}
.p-panel{border:1px solid #e0e9ef;border-radius:13px;background:#fff;padding:20px 23px 18px;box-shadow:0 4px 16px rgba(16,50,75,.03);margin:4px 0 18px}
.p-panel-head{display:flex;justify-content:space-between;align-items:flex-start;gap:15px;margin-bottom:16px}
.p-panel-title{font:800 14px system-ui,-apple-system,'Segoe UI',sans-serif;color:#1c3d55}
.p-panel-sub{font-size:11px;color:#8597a6;margin-top:4px}
.p-status{border-radius:6px;background:#eaf7f1;color:#14816b;font-size:11px;font-weight:750;padding:7px 10px;white-space:nowrap}
.p-status.warn{background:#fff3e7;color:#ae782d}
.p-scale{position:relative;height:86px;margin:8px 14px 4px}
.p-track{position:absolute;left:0;right:0;top:42px;height:10px;border-radius:99px;background:linear-gradient(90deg,#f1d7b4 0%,#f1d7b4 var(--low),#c2e9df var(--low),#c2e9df var(--rec),#c8ddec var(--rec),#c8ddec 100%)}
.p-pin{position:absolute;top:18px;left:var(--pos);transform:translateX(-50%);font:750 11px system-ui,-apple-system,'Segoe UI',sans-serif;color:#fff;background:#1a435f;border-radius:5px;padding:5px 8px;white-space:nowrap}
.p-pin:after{content:'';position:absolute;left:50%;top:100%;height:14px;border-left:2px solid #1a435f}
.p-mark{position:absolute;top:58px;left:var(--pos);transform:translateX(-50%);font:700 10px system-ui,-apple-system,'Segoe UI',sans-serif;color:#708599;white-space:nowrap}
.p-legend{display:flex;gap:16px;flex-wrap:wrap;margin-top:4px;font-size:10px;color:#7b8fa0}
.p-legend i{display:inline-block;width:9px;height:9px;border-radius:3px;margin-right:5px}
.feature{background:#fff;border:1px solid #e0e9ef;border-top:3px solid #168c82;border-radius:12px;padding:23px 22px;min-height:160px}
.feature span{font-size:12px;font-weight:750;letter-spacing:.06em;color:#21888b}.feature h3{font:750 20px system-ui,-apple-system,'Segoe UI',sans-serif;color:#183b54;margin:15px 0 10px}.feature p{font-size:15px;line-height:1.55;color:#526a7d;margin:0}
@media(max-width:1100px){.p-cards{grid-template-columns:repeat(2,minmax(0,1fr))}}
@media(max-width:760px){.block-container{padding:1rem .9rem 3rem!important}.brand{padding:24px 19px!important}.p-cards{grid-template-columns:repeat(2,minmax(0,1fr));gap:9px}.p-card{min-height:132px;padding:15px 12px}.p-card-value{font-size:19px}.p-panel{padding:17px 13px}.p-scale{margin-left:20px;margin-right:20px}.p-mark{font-size:9px}.p-intro{align-items:flex-start}.feature{min-height:0}}
@media(max-width:390px){.p-cards{grid-template-columns:1fr}.p-panel-head{flex-wrap:wrap}}

/* Supporting pricing and revenue components. */
.p-refline{display:flex;align-items:center;justify-content:space-between;gap:24px;flex-wrap:wrap;margin:18px 0 8px;padding:20px 22px;background:#f0f8f7;border:1px solid #cce6e1;border-left:4px solid #138c80;border-radius:11px}
.p-ref-eyebrow{font:750 11px system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:.09em;color:#49786f}
.p-ref-value{font:800 clamp(24px,2.4vw,33px)/1.35 system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:-.045em;color:#087e73;font-variant-numeric:tabular-nums;margin-top:4px}
.p-ref-note{font:500 12px/1.6 system-ui,-apple-system,'Segoe UI',sans-serif;color:#5c7880;max-width:440px}
.rm-decision{padding:16px 19px;border-radius:11px;margin:12px 0 15px;border:1px solid #cde9e0;background:#f1faf7;}
.rm-decision.caution{background:#fff8ec;border-color:#f0dfc1;}
.rm-decision-label{font:750 10px system-ui,-apple-system,'Segoe UI',sans-serif;letter-spacing:.12em;color:#56786f;margin-bottom:6px;}
.rm-decision-title{font:800 clamp(17px,2vw,22px)/1.3 system-ui,-apple-system,'Segoe UI',sans-serif;color:#146b60;}
.rm-decision.caution .rm-decision-title{color:#9c6b24;}
.rm-decision-sub{font:500 12px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif;color:#5e7482;margin-top:5px;}

/* Portfolio release typography: one consistent hierarchy across pages. */
html,body,.stApp {font-size:16px!important;}
[data-testid="stMarkdownContainer"] p {line-height:1.65;}
.section {font-size:12px!important;letter-spacing:.10em!important;margin:18px 0 9px!important;}
.page-heading {margin:12px 0 22px;}
.page-heading h2 {font:800 clamp(27px,2.5vw,34px)/1.22 system-ui,-apple-system,'Segoe UI',sans-serif!important;letter-spacing:-.035em;color:#17384f;margin:0 0 8px;}
.page-heading p {font-size:16px!important;line-height:1.55!important;color:#526a7d;margin:0;}
.feature {min-height:0!important;padding:25px 25px 26px!important;display:flex;flex-direction:column;gap:12px;}
.feature span {font-size:14px!important;letter-spacing:.035em!important;}
.feature h3 {font-size:23px!important;line-height:1.3!important;margin:6px 0 0!important;}
.feature p {font-size:18px!important;line-height:1.55!important;color:#40596b!important;margin:0!important;}
[data-testid="stMetricLabel"] p {font-size:14px!important;}
[data-testid="stExpander"] summary p {font-size:14px!important;}
[data-testid="stRadio"] label p,[data-testid="stSelectbox"] label p,[data-testid="stNumberInput"] label p {font-size:14px!important;}
.p-card-label {font-size:12px!important;}
.p-card-foot {font-size:13px!important;}
.p-panel-sub,.p-intro p {font-size:15px!important;}
.p-intro h2 {font-size:clamp(27px,2.5vw,34px)!important;}
[data-testid="stCaptionContainer"] p {font-size:13px!important;line-height:1.55!important;}
@media(max-width:760px){.feature{padding:21px!important}.feature h3{font-size:21px!important}.feature p{font-size:16px!important}.page-heading h2{font-size:27px!important}}

/* Portfolio typography and compact feature cards */
.feature{min-height:0!important;padding:18px 20px!important;gap:7px!important;justify-content:flex-start!important;border-top:0!important;border-left:3px solid #168c82!important;box-shadow:0 2px 10px rgba(16,50,75,.025);}
.feature-icon{display:flex;align-items:center;color:#168c82;margin-bottom:3px;}.feature-icon svg{width:24px;height:24px;stroke:currentColor;stroke-width:1.9;fill:none;stroke-linecap:round;stroke-linejoin:round;}
.feature h3{font-size:20px!important;line-height:1.25!important;margin:0!important;letter-spacing:-.02em;}
.feature p{font-size:16px!important;line-height:1.45!important;margin:0!important;}
.page-heading h2,.p-intro h2{font-size:clamp(29px,2.5vw,35px)!important;line-height:1.22!important;}
.page-heading p,.p-intro p{font-size:16px!important;line-height:1.5!important;}
[data-testid="stRadio"] label p{font-size:15px!important;}
@media(max-width:760px){.feature{min-height:125px!important;padding:17px!important}.feature h3{font-size:21px!important}.feature p{font-size:16px!important}}

/* Navigation: tab-style labels without form radio circles. */
.st-key-main_navigation [role="radiogroup"]{display:flex!important;flex-wrap:wrap!important;gap:5px!important;border-bottom:1px solid #dce6ec!important;padding-bottom:4px!important;}
.st-key-main_navigation [role="radiogroup"] label{position:relative!important;padding:11px 14px!important;border-radius:8px 8px 0 0!important;background:transparent!important;cursor:pointer!important;margin:0!important;}
.st-key-main_navigation [role="radiogroup"] label:has(input:checked){background:#e7f2f2!important;box-shadow:inset 0 -3px 0 #138a80!important;}
.st-key-main_navigation [role="radiogroup"] label:has(input:checked) p{color:#126d70!important;font-weight:750!important;}
.st-key-main_navigation [role="radiogroup"] label [data-testid="stMarkdownContainer"] p{font-size:15px!important;white-space:nowrap!important;color:#516a7c!important;}
.st-key-main_navigation [role="radiogroup"] label [data-baseweb="radio"]>div:first-child{position:absolute!important;width:1px!important;height:1px!important;opacity:0!important;overflow:hidden!important;}
.st-key-main_navigation [role="radiogroup"] label:focus-within{outline:2px solid #138a80;outline-offset:-2px;}
@media(max-width:760px){.st-key-main_navigation [role="radiogroup"] label{padding:8px 10px!important}.st-key-main_navigation [role="radiogroup"] label [data-testid="stMarkdownContainer"] p{font-size:13px!important}}
</style>''',unsafe_allow_html=True)
_banner_path = Path(__file__).resolve().parent / 'assets' / 'maritime_banner.webp'
if _banner_path.exists():
    _banner_data = base64.b64encode(_banner_path.read_bytes()).decode('ascii')
    st.markdown(f'''<style>.brand{{background-image:linear-gradient(90deg,rgba(5,29,45,.74),rgba(5,29,45,.34) 58%,rgba(5,29,45,.08)),url("data:image/webp;base64,{_banner_data}")!important;background-position:center!important;background-size:cover!important}}</style>''',unsafe_allow_html=True)
st.markdown('''<div class="brand"><div class="brand-eyebrow">SHIPPING ANALYTICS</div><h1>Ocean Freight Pricing &amp; Analytics</h1><p>BOOKING FORECASTING &nbsp; · &nbsp; CAPACITY OPTIMIZATION &nbsp; · &nbsp; PRICING SCENARIOS</p></div>''',unsafe_allow_html=True)

base=Path(__file__).resolve().parent

@st.cache_data(show_spinner=False)
def load_demo_datasets():
    """Load bundled CSVs with explicit deployment diagnostics. Never invent missing fields."""
    loaded = {}
    problems = []
    for kind, columns in REQUIRED.items():
        path = base / 'data' / f'{kind}.csv'
        if not path.is_file():
            problems.append(f'{path.relative_to(base)}: file missing from deployment')
            continue
        try:
            raw = pd.read_csv(path, encoding='utf-8-sig')
            raw.columns = raw.columns.astype(str).str.strip().str.upper()
            absent = [col for col in columns if col not in raw.columns]
            if absent:
                problems.append(f'{path.relative_to(base)}: missing {", ".join(absent)}; found {", ".join(raw.columns)}')
                continue
            loaded[kind] = validate(kind, raw)
        except (ValueError, OSError, UnicodeError, pd.errors.ParserError) as exc:
            problems.append(f'{path.relative_to(base)}: {exc}')
    return loaded, problems

if 'datasets' not in st.session_state:
    _demo_datasets, _demo_problems = load_demo_datasets()
    if _demo_problems:
        st.error('Demo data schema mismatch — deployment files need to be updated.')
        st.markdown('The app code and CSV files must come from the same release. Update the **entire data/ folder** in GitHub, not only app.py or engine.py.')
        with st.expander('File diagnostics', expanded=True):
            for _problem in _demo_problems:
                st.code(_problem, language=None)
            st.caption('Do not replace missing financial columns with zero: that would produce misleading contribution figures.')
        st.info('After committing the matching CSV files, reboot the app from Streamlit Community Cloud.')
        st.stop()
    st.session_state.datasets = _demo_datasets
with st.sidebar:
    st.header('Workspace')
    company=st.text_input('Company display name','Demo Shipping Co.')
    st.caption('Demo settings apply to this session only.')
    st.divider()
    st.subheader('Dataset Settings')
    for k in REQUIRED:
        st.caption(f'{k.title()}: {len(st.session_state.datasets[k]):,} rows')
    if st.button('Reset all to synthetic demo data',use_container_width=True):
        _reset_data, _reset_errors = load_demo_datasets()
        if _reset_errors:
            st.error('Cannot reset: bundled CSVs do not match this release.')
        else:
            st.session_state.datasets = _reset_data
            st.session_state.update({k:pd.read_csv(base/'data'/f'{k}.csv') for k in ('service_costs','thc_tariff','eqi_master')})
            st.rerun()
    st.divider()
    st.caption('Demo only · No persistent storage')
for _name in ('service_costs','thc_tariff','eqi_master'):
    if _name not in st.session_state:
        st.session_state[_name]=pd.read_csv(base/'data'/f'{_name}.csv')
D=st.session_state.datasets

@st.cache_data(show_spinner=False, max_entries=72)
def _cached_seasonal_backtest(bookings, service, lead):
    return seasonal_backtest(bookings, service, lead)

@st.cache_data(show_spinner=False, max_entries=64)
def _cached_dpf(reference, market):
    return fit_dpf(generate_panel(reference, market=market))

@st.cache_data(show_spinner=False, max_entries=24)
def _cached_dpf_voyage(fit, reference, current, break_even, pickup_cntr,
                       rotation, pol, pod, competing, leg_cap, teu, draws):
    return optimize_dpf_voyage(fit,reference,current,break_even,pickup_cntr,
                               rotation,pol,pod,competing,leg_cap,teu,
                               draws=draws,holdout_draws=max(80,draws*2))

PAGES=['Overview','Freight Pricing','Booking Forecasting','Capacity Optimization','Demo Data']
page=st.radio('Navigation',PAGES,index=1,horizontal=True,key='main_navigation',label_visibility='collapsed')
if page == PAGES[0]:
    st.markdown('<div class="page-heading"><h2>Ocean Freight Pricing &amp; Analytics</h2><p>Analyze freight contribution, forecast bookings, and evaluate capacity allocation.</p></div>',unsafe_allow_html=True)
    x,y,z=st.columns(3)
    x.metric('Synthetic shipments',f'{len(D["shipments"]):,}')
    y.metric('Voyages',f'{D["bookings"].VOYAGE.nunique():,}')
    z.metric('Port pairs',f'{D["rates"][["POL","POD"]].drop_duplicates().shape[0]:,}')
    st.markdown('### What you can do')
    c1,c2,c3=st.columns(3)
    with c1:
        st.markdown('<div class="feature"><div class="feature-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 17l6-6 4 4 8-9"/><path d="M15 6h6v6"/></svg></div><h3>Freight Pricing</h3><p>Rates, margins &amp; pricing scenarios</p></div>',unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="feature"><div class="feature-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 3v18h18"/><path d="M6 16l5-6 4 3 5-8"/></svg></div><h3>Booking Forecasting</h3><p>Booking pickup &amp; utilization</p></div>',unsafe_allow_html=True)
    with c3:
        st.markdown('<div class="feature"><div class="feature-icon"><svg viewBox="0 0 24 24" aria-hidden="true"><path d="M3 17l2 3h14l2-3-3-7H6z"/><path d="M8 10V5h8v5"/><path d="M3 22c2-1 4-1 6 0 2-1 4-1 6 0 2-1 4-1 6 0"/></svg></div><h3>Capacity Optimization</h3><p>Capacity allocation &amp; contribution</p></div>',unsafe_allow_html=True)
    st.caption('Synthetic data · AI-assisted research prototype · Download sample data under Demo Data. Do not upload confidential records to public apps.')
if page == PAGES[1]:
    import html
    from pricing_model import quote,lookup_tariff,validate_pricing_tables,STRUCTURES,TERMS
    st.markdown('<div class="p-intro"><div><h2>Freight Pricing</h2><p>Compare rates, margins, and pricing scenarios.</p></div><span class="p-pill">SYNTHETIC DEMO</span></div>',unsafe_allow_html=True)
    with st.expander('How to use · 3 steps', expanded=False):
        st.markdown('**1. Set the shipment:** choose POL, POD, equipment, OF, rate structure and term.\n\n**2. Choose a voyage:** review forecast utilization and MC.\n\n**3. Click Evaluate recommended OF:** compare the suggested rate with your current OF and inspect the simulated MC difference.\n\n**Important:** all rates, demand and price elasticity are synthetic; this is a portfolio decision-support demonstration, not a live market tariff.')
    network=st.session_state['service_costs']; thc_master=st.session_state['thc_tariff']; eqi_master=st.session_state['eqi_master']
    # One interface: every listed intra-Asia route has matching synthetic cost,
    # exact historical shipments, voyage snapshots, capacity and quote-market data.
    a,b,c=st.columns(3)
    pol=a.selectbox('POL',sorted(network.POL.unique()),index=sorted(network.POL.unique()).index('SGSIN'),key='p_pol')
    pod_opts=sorted(network.loc[(network.POL==pol)&(network.POD.str[:2]!=pol[:2]),'POD'].unique())
    pod=b.selectbox('POD',pod_opts,index=(pod_opts.index('VNHPH') if 'VNHPH' in pod_opts else 0),key='p_pod')
    equipment_opts=sorted(network.loc[(network.POL==pol)&(network.POD==pod),'CNTR'].unique())
    equip=c.selectbox('Equipment',equipment_opts,key='p_cntr')
    st.caption('Fictional intra-Asia rates and demand · USD per container')
    d=st.container()

    of=d.number_input('Ocean Freight · USD/CNTR',min_value=1.,value=280.,step=10.,key='p_of')
    a,b,c=st.columns([1.8,1,.45])
    structure=a.selectbox('Rate Structure',STRUCTURES,key='p_structure')
    term=b.selectbox('Term',TERMS,key='p_term')
    soc=c.checkbox('SOC',key='p_soc')
    advanced=st.toggle('Advanced Pricing',value=False,key='p_advanced')
    qty=1; bl_count=1; custom=[]
    if advanced:
        with st.expander('Shipment & surcharge settings',expanded=True):
            qa,qb=st.columns(2)
            qty=int(qa.number_input('Containers',min_value=1,value=1,step=1,key='p_qty'))
            bl_count=int(qb.number_input('Bills of Lading',min_value=1,value=1,step=1,key='p_bl'))
            st.caption('BK is included and excluded from shipment contribution. ODOC/DDOC or additional charges are optional revenue lines; they do not add costs already represented in VC.')
            empty=pd.DataFrame({'Charge':pd.Series(dtype='str'),'Amount':pd.Series(dtype='float'),'Basis':pd.Series(dtype='str'),'Treatment':pd.Series(dtype='str')})
            edited=st.data_editor(empty,num_rows='dynamic',hide_index=True,key='p_custom',column_config={
                'Charge':st.column_config.TextColumn('Charge'),
                'Amount':st.column_config.NumberColumn('Amount · USD',min_value=0.),
                'Basis':st.column_config.SelectboxColumn('Basis',options=['Per CNTR','Per BL']),
                'Treatment':st.column_config.SelectboxColumn('Treatment',options=['Included','Subject To'])})
            custom=edited.dropna(how='all').to_dict('records')
    with st.expander('Service preferences · optional', expanded=False):
        max_transit=st.number_input('Maximum acceptable transit time (days)',min_value=1,max_value=180,value=45,step=1,key='p_max_transit')
        st.caption('Only services with a stated transit time at or below this limit are eligible. Actual space availability remains unverified.')
    matches=network[(network.POL==pol)&(network.POD==pod)&(network.CNTR==equip)].copy()
    if matches.empty:st.error('No service cost available for this route and equipment.')
    else:
        outcomes=[]
        excluded_transit=0
        for route in matches.itertuples(index=False):
            transit=getattr(route,'TRANSIT_DAYS',None)
            if pd.notna(transit) and float(transit)>max_transit:
                excluded_transit+=1
                continue
            try:
                thc_values,eqi_value=lookup_tariff(route,thc_master,eqi_master)
                q=quote(route,thc_values,eqi_value,of,structure,term,soc,qty,bl_count,custom)
                outcomes.append((route,q))
            except (ValueError,KeyError,TypeError) as exc:st.warning(f'{route.SVC}: {exc}')
        if excluded_transit:
            st.caption(f'{excluded_transit} service option(s) excluded by the transit-time preference.')
        if not outcomes:
            st.warning('No eligible cost-evaluated services. Increase the transit-time limit or select another port pair.')
        if outcomes:
            outcomes.sort(key=lambda pair:pair[1]['mc3_per_cntr'],reverse=True)
            labels=[f'{r.SVC} · {r.ROUTING}' for r,q in outcomes]
            selected=st.selectbox('Service / Routing',labels,index=0,key='p_service')
            route,q=outcomes[labels.index(selected)]
            st.markdown('<div class="section">Pricing summary</div>',unsafe_allow_html=True)
            context=f'<div class="p-context"><span>{html.escape(pol)} → {html.escape(pod)}</span><span>{html.escape(str(route.SVC))}</span><span>{html.escape(equip)}</span><span>{html.escape(term)}</span><span>{"SOC" if soc else "COC"}</span><span>{qty} CNTR</span></div>'
            st.markdown(context,unsafe_allow_html=True)
            def card(label,value,description,tone=''):
                return f'<div class="p-card {tone}"><div class="p-card-label">{html.escape(label)}</div><div class="p-card-value">USD {value:,.2f}</div><div class="p-card-foot">{html.escape(description)}</div></div>'
            historical_ref=historical_of_reference(D['shipments'],pol,pod,equip)
            if historical_ref.get('proxy'):
                historical_ref={'status':'insufficient','reason':'No comparable exact-route history; broad-market averages are not a price recommendation.'}
            # Render the executive summary once, then populate the recommendation from
            # the SAME voyage optimizer result used by the detailed analysis below.
            # A placeholder avoids executing the costly optimizer twice.
            summary_slot=st.empty()
            recommended_of=None
            recommendation_note='Not evaluated · see voyage analysis below'
            recommendation_supported=False
            def render_pricing_summary():
                rec_card=(card('Suggested OF',recommended_of,recommendation_note,'recommended')
                          if recommended_of is not None else
                          '<div class="p-card recommended"><div class="p-card-label">Suggested OF</div><div class="p-card-value">Not evaluated</div><div class="p-card-foot">'+html.escape(recommendation_note)+'</div></div>')
                hist_card=(card('Historical OF',historical_ref['of'],historical_ref['scope']+' · '+str(historical_ref['voyages'])+' voyages','slate')
                           if historical_ref['status']=='ok' else
                           '<div class="p-card slate"><div class="p-card-label">Historical OF</div><div class="p-card-value">N/A</div><div class="p-card-foot">Insufficient matching history</div></div>')
                summary_slot.markdown('<div class="p-cards">'+''.join([
                    card('Current OF',of,'Your entered ocean freight','blue'),
                    rec_card,
                    card('MC / CNTR',q['mc3_per_cntr'],'Contribution at current OF'),
                    hist_card])+'</div>',unsafe_allow_html=True)
            render_pricing_summary()
            st.caption('Suggested OF is based on a synthetic pricing scenario. Select Evaluate to calculate it.')
            forecast_for_volume=None
            # Forecast-driven advisory: data-derived pressure, never a fixed OF multiplier.
            with st.container(border=True):
                st.markdown('#### 1 · Voyage demand forecast')
                caprows=D['capacity'][(D['capacity'].SVC.astype(str)==str(route.SVC)) & (D['capacity'].POD.astype(str)==str(pod))]
                bkrows=D['bookings'][D['bookings'].SVC.astype(str)==str(route.SVC)]
                if caprows.empty or bkrows.empty:
                    st.caption('No matching voyage forecast. Cost-based pricing remains available.')
                else:
                    eligible_voyages=sorted(set(caprows.VOYAGE.astype(str)) & set(bkrows.VOYAGE.astype(str)))
                    if not eligible_voyages:
                        st.caption('No common voyage in capacity and booking history.')
                    else:
                        voyage=st.selectbox('Voyage',eligible_voyages,index=len(eligible_voyages)-1,key='p_forecast_voyage')
                        lead=st.selectbox('Forecast horizon · days before ETD',[28,21,14,7,3,0],index=2,key='p_forecast_lead')
                        snap=bkrows[(bkrows.VOYAGE.astype(str)==voyage)&(bkrows.DAYS_TO_ETD==lead)]
                        cap=caprows[caprows.VOYAGE.astype(str)==voyage]
                        if snap.empty or cap.empty:
                            st.caption('Selected voyage has no matching booking snapshot or capacity.')
                        else:
                            snap=snap.sort_values('SNAPSHOT_DATE').iloc[-1]
                            cap_teu=float(cap.BSA_TEU.iloc[0])
                            asof=pd.Timestamp(snap.SNAPSHOT_DATE)
                            sf=seasonal_predict(D['bookings'],str(route.SVC),lead,float(snap.BOOKED_TEU),asof,asof+pd.Timedelta(days=lead))
                            validation=_cached_seasonal_backtest(D['bookings'],str(route.SVC),lead)
                            advisory=forecast_price_advise(sf,cap_teu,validation)
                            if advisory['status']=='ok':
                                forecast_for_volume={'remaining_teu':max(0.,float(advisory['forecast'])-float(snap.BOOKED_TEU)), 'capacity_teu':cap_teu, 'current_booked_teu':float(snap.BOOKED_TEU), 'days':lead, 'utilization':float(advisory['utilization'])}
                                x,y,z=st.columns(3)
                                x.metric('Final booking forecast',f"{advisory['forecast']:,.0f} TEU")
                                y.metric('Forecast capacity pressure',f"{advisory['utilization']:.0%}")
                                z.metric('Historical forecast WAPE',f"{advisory['wape']:.1%}")
                                st.progress(min(1.,max(0.,advisory['utilization'])),text=f"{advisory['forecast']:.0f} forecast TEU / {cap_teu:.0f} available TEU")
                                st.markdown('**'+advisory['label']+'**')
                                st.caption(advisory['reason']+' '+advisory['method']+f" selected from {advisory['n']} time-ordered backtests. No automatic OF increase or decrease is inferred.")
                                if advisory['p10'] is not None:
                                    st.caption(f"Illustrative P10–P90 final booking: {advisory['p10']:.0f}–{advisory['p90']:.0f} TEU; interval is not statistically calibrated.")
                            else:
                                st.caption('Forecast advisory withheld: '+advisory['reason'])
                            st.caption('Booking forecast is net pickup, not unconstrained demand or guaranteed lifting. Capacity is the selected voyage scenario, not verified live vessel space.')
            # Research-informed price-volume DPF; never run heavy LP on ordinary widget changes.
            with st.container(border=True):
                st.markdown('#### 2 · Recommended ocean freight')
                st.caption('Compare OF options by expected future voyage MC. Existing bookings are not repriced.')
                if historical_ref['status']!='ok' or forecast_for_volume is None:
                    st.info('Matching historical OF and booking forecast are required.')
                else:
                    try:
                        ref=float(historical_ref['of'])
                        teu=float(TEU_FACTORS.get(equip,1.))
                        remaining=max(0.,float(forecast_for_volume['capacity_teu'])-float(forecast_for_volume['current_booked_teu']))
                        pickup=max(0.,float(forecast_for_volume['remaining_teu']))
                        rot=pd.read_csv(base/'data'/'rotations.csv')
                        match=rot[rot.SVC.astype(str)==str(route.SVC)]
                        comp=D['capacity'][(D['capacity'].SVC.astype(str)==str(route.SVC))&(D['capacity'].VOYAGE.astype(str)==str(voyage))] if 'voyage' in locals() else pd.DataFrame()
                        if match.empty or comp.empty or remaining<teu:
                            st.info('No corresponding rotation, capacity or available space scenario.')
                        else:
                            market_key=f'{str(pol)[:2]}-{str(pod)[:2]}'
                            fit=_cached_dpf(ref,market_key)
                            st.caption(f"Synthetic DPF elasticity {fit['elasticity']:.2f} · synthetic holdout MAE {fit['mae']:.1f} vs baseline {fit['baseline_mae']:.1f} containers")
                            if not fit['fit_ok']:
                                st.warning('DPF did not outperform its holdout baseline; no optimized rate is offered.')
                            else:
                                with st.expander('Simulation assumptions',expanded=False):
                                    elasticity_scenario=st.number_input('Price elasticity (scenario)',min_value=-5.0,max_value=-0.05,value=float(round(fit['elasticity'],2)),step=0.1,format='%.2f',help='Synthetic estimate by default. For private analysis, enter a separately estimated elasticity; changing this value does not estimate elasticity from your CSV files.',key='dpf_elasticity_scenario')
                                    demand_scale=st.slider('Remaining demand sensitivity',.5,2.,1.,.1,key='dpf_scale')
                                    draws=st.select_slider('Monte Carlo draws',options=[10,20,40,80],value=20,key='dpf_draws')
                                leg_cap=tuple([remaining]*(len(str(match.iloc[0].ROTATION).split('>'))-1))
                                # Aggregate current booked TEU is not actual leg occupancy; scenario only.
                                import hashlib,pickle
                                scenario_fit={**fit,'elasticity':float(elasticity_scenario)}
                                args=(scenario_fit,ref,float(of),float(q['break_even_of']),pickup*demand_scale/teu,
                                      str(match.iloc[0].ROTATION),str(pol),str(pod),comp,leg_cap,teu,draws)
                                signature=hashlib.sha256(pickle.dumps((ref,float(of),float(q['break_even_of']),
                                    pickup,demand_scale,elasticity_scenario,comp.to_json(),leg_cap,teu,draws,
                                    structure,term,bool(soc),int(qty),float(q['mc3_per_cntr']),
                                    str(pol),str(pod),str(route.SVC),str(voyage)))).hexdigest()
                                saved=st.session_state.get('dpf_pricing_result')
                                if st.button('Evaluate recommended OF',type='primary',key='evaluate_dpf'):
                                    with st.spinner('Evaluating price–volume and multi-leg scenarios...'):
                                        result=_cached_dpf_voyage(*args)
                                    saved={'signature':signature,'result':result}
                                    st.session_state['dpf_pricing_result']=saved
                                if saved is None or saved['signature']!=signature:
                                    st.info('Select Evaluate to compute the Recommended OF for this voyage. Previous results are hidden when inputs change.')
                                else:
                                    result=saved['result'];best=result['best'];current=result['current'];h=result['holdout']
                                    recommended_of=float(best['OF'])
                                    recommendation_supported=bool(h['supported_uplift'])
                                    recommendation_note=('Synthetic holdout supports improvement' if recommendation_supported else 'Scenario only · improvement not demonstrated')
                                    render_pricing_summary()
                                    a,b,c=st.columns(3)
                                    a.metric('Suggested OF',f"USD {best['OF']:,.0f}")
                                    b.metric('Future new volume at suggested OF',f"{best['Expected new CNTR']:.1f} CNTR")
                                    c.metric('Future voyage MC',f"USD {best['Expected voyage future MC3']:,.0f}")
                                    st.caption(f"At current OF: USD {current['Expected voyage future MC3']:,.0f} future MC · change: USD {result['delta']:+,.0f} · incremental containers vs current OF: {h['incremental_cntr']:+.1f} (holdout).")
                                    st.caption(f"Independent paired holdout MC difference USD {h['mean_delta']:+,.0f}; approximate 95% Monte Carlo interval [{h['ci95_low']:+,.0f}, {h['ci95_high']:+,.0f}].")
                                    if not recommendation_supported:
                                        st.warning('No statistically supported uplift in the synthetic holdout. Maintain current OF as the conservative reference.')
                                    st.line_chart(result['curve'].set_index('OF')[['Expected voyage future MC3']],height=220)
                                    with st.expander('See model assumptions and full price comparison'):
                                        st.dataframe(result['curve'].round(2),hide_index=True,use_container_width=True)
                                        st.caption(result['limitations'])
                                    st.caption('Synthetic demonstration, not a verified market tariff. Demand is anchored to historical net pickup; no causal elasticity is claimed.')
                    except (ValueError,KeyError,TypeError,RuntimeError) as exc:
                        st.info(f'Price–volume scenario unavailable: {exc}')

            st.markdown('<div class="section">3 · Service comparison</div>',unsafe_allow_html=True)
            comp=pd.DataFrame([{'Service':r.SVC,'Routing':r.ROUTING,'Terminal VC':q2['vc'],'EQI':q2['eqi'],'MC / CNTR':q2['mc3_per_cntr'],'Transit days':getattr(r,'TRANSIT_DAYS',None),'Capacity':'Unknown','Status':'Highest MC' if i==0 else 'Alternative'} for i,(r,q2) in enumerate(outcomes)])
            st.dataframe(comp,hide_index=True,use_container_width=True,column_config={'Terminal VC':st.column_config.NumberColumn(format='$%.2f'),'MC / CNTR':st.column_config.NumberColumn(format='$%.2f')})
            st.caption('Preferred = highest MC among options passing the transit-time filter. Space, sailing date, and weight availability remain unverified.')

            selected_thc,selected_eqi=lookup_tariff(route,thc_master,eqi_master)
            with st.expander('Cost breakdown · optional',expanded=False):
                st.metric('Break-even OF · MC = 0',f"USD {q['break_even_of']:,.2f}")
                st.caption('Analytical break-even may be negative; Lowest OF remains USD 1.')
                st.dataframe(pd.DataFrame([
                    {'Item':'Ocean Freight revenue / CNTR','USD':of},
                    {'Item':'Origin THC billed / CNTR','USD':q['othc']},
                    {'Item':'Destination THC billed / CNTR','USD':q['dthc']},
                    {'Item':'Origin terminal cost / CNTR','USD':0 if term.startswith('FI/') else float(route.ORIGIN_COST)},
                    {'Item':'Transshipment terminal cost / CNTR','USD':float(route.TS_COST)},
                    {'Item':'Destination terminal cost / CNTR','USD':0 if term.endswith('/FO') else float(route.DEST_COST)},
                    {'Item':'Applicable EQI / CNTR','USD':q['eqi']},
                    {'Item':'Total shipment revenue','USD':q['revenue']},
                    {'Item':'Total shipment MC','USD':q['mc3']},
                ]),hide_index=True,use_container_width=True)
                if q['custom_lines']:st.dataframe(pd.DataFrame(q['custom_lines']),hide_index=True)


if page == PAGES[2]:
    st.markdown('<div class="page-heading"><h2>Booking Forecasting</h2><p>Estimate final bookings and capacity utilization.</p></div>',unsafe_allow_html=True)
    bk=D['bookings']
    svc=st.selectbox('Service',sorted(bk.SVC.unique()),key='bsvc')
    days=st.selectbox('Days to ETD',sorted(bk.DAYS_TO_ETD.unique(),reverse=True),index=2,key='bdays')
    candidates=bk[(bk.SVC==svc)&(bk.DAYS_TO_ETD==days)].copy().sort_values('SNAPSHOT_DATE')
    voyage=st.selectbox('Voyage',list(reversed(candidates.VOYAGE.astype(str).unique())),key='b_voyage')
    selected=candidates[candidates.VOYAGE.astype(str)==voyage].iloc[-1]
    current=st.number_input('Current booked TEU',min_value=0.,value=float(selected.BOOKED_TEU),step=1.)
    etd=pd.Timestamp(selected.SNAPSHOT_DATE)+pd.Timedelta(days=int(days))
    seasonal=seasonal_predict(bk,svc,days,current,selected.SNAPSHOT_DATE,etd)
    if seasonal:
        a,b,c=st.columns(3)
        a.metric('Forecast Final Booking',f"{seasonal['forecast']:,.0f} TEU")
        b.metric('Forecast Utilization',f"{seasonal['forecast']/float(selected.BSA):.1%}")
        c.metric('Remaining Net Pickup',f"{seasonal['pickup']:+,.0f} TEU")
        st.caption(f"{seasonal['season']} · {seasonal['n']} completed historical voyages · {seasonal['season_n']} same-season examples · Scenario P10–P90 {seasonal['p10']:.0f}–{seasonal['p90']:.0f} TEU")
    else:
        st.info('Insufficient completed historical voyages for time-safe seasonal forecasting.')
    test=seasonal_backtest(bk,svc,days)
    if test['n']:
        with st.expander('Forecast validation · walk-forward',expanded=False):
            a,b,c=st.columns(3)
            a.metric('Seasonal WAPE',f"{test['seasonal']['wape']:.1%}")
            b.metric('Nonseasonal WAPE',f"{test['baseline']['wape']:.1%}")
            c.metric('P10–P90 Coverage',f"{test['coverage']:.0%}")
            st.caption(f"{test['n']} strictly prior-outcome forecasts. Seasonal effects are shrinkage estimates; P10–P90 are heuristic residual ranges, not calibrated prediction intervals.")
            grouped=test['rows'].assign(abs_err=lambda x:(x.seasonal-x.actual).abs()).groupby('season',as_index=False).agg(voyages=('voyage','count'),MAE=('abs_err','mean'))
            st.dataframe(grouped,hide_index=True,use_container_width=True)
    st.caption('Final booking is net booked TEU, not actual lifted cargo or unconstrained demand. Holiday effects in the demo data are synthetic assumptions.')
    st.divider()
    st.markdown('<div class="section">Historical Lifting Forecast</div>',unsafe_allow_html=True)
    sh=D['shipments'];a,b=st.columns(2);fs=a.selectbox('Service',sorted(sh.SVC.unique()),key='fsvc');fp=b.selectbox('POD',sorted(sh[sh.SVC==fs].POD.unique()),key='fpod')
    f=lifting_forecast(sh,fs,fp)
    if f:
        a,b,c,d=st.columns(4);a.metric('Forecast Monthly Lifting',f'{f["forecast"]:.0f} TEU');b.metric('Rolling MAE',f'{f["mae"]:.0f} TEU');c.metric('Rolling WAPE',f'{f["wape"]:.1%}' if np.isfinite(f['wape']) else 'N/A');d.metric('Bias',f'{f["bias"]:+.1f} TEU')
        chart=f['monthly'].rename('Actual').to_frame();chart['Rolling baseline']=chart.Actual.shift(1).rolling(4).mean();chart.index=chart.index.astype(str);st.line_chart(chart)
        st.caption('Four-month rolling mean baseline with expanding historical backtest; forecasts describe lifted volume, not uncensored market demand.')
    else:st.warning('At least six months of lifting history are required.')
if page == PAGES[3]:
    st.markdown('<div class="page-heading"><h2>Capacity Optimization</h2><p>Compare vessel space allocation scenarios.</p></div>',unsafe_allow_html=True)
    with st.expander('Research validation · synthetic booking policies',expanded=False):
        @st.cache_data(show_spinner=False)
        def _research_demo():
            return evaluate_policies(generate_events(seed=731,voyages_per_service=20))
        event_upload=None
        try:
            validation=evaluate_policies(pd.read_csv(event_upload)) if event_upload is not None else _research_demo()
            summary=validation['summary']
            fcfs=float(summary.loc[summary.Policy=='FCFS','Expected_MC3'].iloc[0])
            gain=validation['mean_gain_vs_fcfs']
            a,b,c=st.columns(3)
            a.metric('Holdout voyages',f"{validation['n_holdout_voyages']:,}")
            b.metric('Dynamic vs FCFS · MC/voyage',f"${gain:+,.0f}")
            c.metric('Dynamic wins',f"{validation['win_rate']:.0%}")
            chart=summary.set_index('Policy')[['Expected_MC3']]
            st.bar_chart(chart,horizontal=True,color='#168b83',height=210)
            st.dataframe(summary.rename(columns={'Expected_MC3':'Avg MC','P10_MC3':'P10','CVaR10_MC3':'CVaR10'}),hide_index=True,use_container_width=True,
                column_config={k:st.column_config.NumberColumn(k,format='$%.0f') for k in ['Avg MC','P10','CVaR10','Total_MC3']})
            st.caption('All policy parameters are fixed using earlier voyages only. The holdout uses the same requests and cancellations for every policy. A negative improvement is reported, not hidden.')
            with st.expander('Download synthetic event template / validation details',expanded=False):
                demo_events=generate_events(seed=731,voyages_per_service=20)
                st.download_button('Download booking-event CSV template',demo_events.head(200).to_csv(index=False).encode('utf-8'),file_name='booking_events_template.csv',mime='text/csv',key='research_template')
                st.caption('Rows represent request arrivals, including requests that might be rejected by a policy. MC is per booking, TEU and weight are per booking, and CANCELLED is an observed/synthetic eventual outcome. Data must be used only in an approved private deployment.')
            with st.expander('Model assumptions & train/test split',expanded=False):
                st.dataframe(validation['folds'],hide_index=True,use_container_width=True)
                st.write('Synthetic event arrivals have variable lead times, MC unrelated to arrival order, contract/spot segments and cancellations. Each accepted booking occupies every traversed leg in TEU and tons. Cancellation is modeled without replacement. No price-response model or company-level validation.')
        except (ValueError,KeyError) as exc:
            st.warning(f'Policy validation unavailable: {exc}')
    st.divider()

    st.caption('Capacity scenarios use synthetic demand; lifting history does not reveal rejected demand.')
    mode=st.radio('Model input mode',['Demo / Scenario','Historical lifting proxy'],horizontal=True,help='Historical proxy is NOT unconstrained market demand and cannot validate booking arrival order.')
    cp=D['capacity'];cs=st.selectbox('Service',sorted(cp.SVC.unique()),key='csvc')
    cv=st.selectbox('Voyage',sorted(cp[cp.SVC==cs].VOYAGE.unique()),key='cvoy')
    subset=cp[(cp.SVC==cs)&(cp.VOYAGE==cv)].copy()
    default_cap=float(subset.BSA_TEU.iloc[0]);cap=st.number_input('Available capacity (TEU)',min_value=1.,value=default_cap,step=10.)
    with st.expander('Linked booking forecast for this voyage',expanded=False):
        forecast_days=st.selectbox('Days to ETD',[28,21,14,7,3,0],index=2,key='r_bridge_days')
        linked=forecast_voyage(D['bookings'],cs,cv,forecast_days)
        if linked and linked['status']=='ok':
            a,b,c=st.columns(3)
            a.metric('Forecast final booking',f"{linked['forecast']:.0f} TEU")
            b.metric('Forecast utilization',f"{linked['forecast']/cap:.1%}")
            c.metric('Prior completed voyages',str(linked['n']))
            st.caption('The forecast is an aggregate voyage-level diagnostic. It is NOT automatically distributed to POD demand: no defensible POD split is available from this forecast alone.')
        else:st.info('Insufficient strictly historical booking outcomes for a forecast at this lead time.')
    st.markdown('#### POD demand scenario')
    validation=validate_pod_models(D['shipments'],cs)
    gate=advisory_gate(validation)
    if validation['status']=='ok':
        st.caption(f"Best historical POD mix: {validation['best_model']} · WAPE {validation['scores'].iloc[0].WAPE:.1%} · {validation['n_voyages']} voyages")
    if gate['status']!='eligible':st.warning('Forecast-linked decision support is experimental: '+gate['reason'])
    bridge_mode=st.checkbox('Use forecast-informed POD scenario',value=False,disabled=gate['status']!='eligible',key='r_forecast_pod_mode')
    linked_scenario=None
    if bridge_mode:
        pod_bridge=forecast_pod_selected(D['bookings'],D['shipments'],cp,cs,cv,forecast_days,model=gate['model'])
        if pod_bridge['status']=='ok':
            linked_scenario=pod_bridge['scenario']
            u,v,w=st.columns(3)
            u.metric('Forecast demand proxy',f"{linked_scenario.DEMAND_TEU.sum():.0f} TEU")
            v.metric('Historical voyages',str(pod_bridge['historical_voyages']))
            w.metric('PODs without history',str(pod_bridge['uncovered_pods']))
            st.dataframe(linked_scenario[['POD','HISTORICAL_SHARE','DEMAND_TEU','P10_TEU','P90_TEU','MC_PER_TEU']],hide_index=True,use_container_width=True,column_config={'HISTORICAL_SHARE':st.column_config.NumberColumn(format='%.1%%')})
            st.caption('Forecast P10/P90 are empirical pickup scenarios, not calibrated confidence intervals. POD shares are historical lifting proxies; zero-share PODs may still have real demand.')
        else:
            st.warning('Forecast-informed POD scenario unavailable: insufficient strictly prior booking outcomes or relevant historical POD lifting. The editable capacity.csv scenario remains available.')
    st.subheader('1 · Capacity Allocation')
    st.caption('Source: synthetic capacity.csv. DEMAND_TEU is a scenario estimate, not realized lifting; MC_PER_TEU is a scenario contribution. Voyage demand may exceed BSA; actual lifting must not exceed BSA absent documented extra capacity.')
    with st.expander('Edit voyage demand and MC for this scenario'):
        scenario=st.data_editor((linked_scenario if linked_scenario is not None else subset)[['POD','DEMAND_TEU','MC_PER_TEU']],num_rows='fixed',hide_index=True,key=f'scen_{cs}_{cv}_{int(bridge_mode)}')
    try:
        scenario['DEMAND_TEU']=pd.to_numeric(scenario.DEMAND_TEU,errors='raise')
        scenario['MC_PER_TEU']=pd.to_numeric(scenario.MC_PER_TEU,errors='raise')
        if (scenario.DEMAND_TEU<0).any():raise ValueError('Demand cannot be negative')
        alloc=allocate(scenario,cap)
        st.dataframe(alloc[['POD','DEMAND_TEU','MC_PER_TEU','ALLOCATED_TEU','TOTAL_MC']],hide_index=True,use_container_width=True)
        a,b,c=st.columns(3);a.metric('Allocated TEU',f'{alloc.ALLOCATED_TEU.sum():.1f}');b.metric('Scenario contribution',f'${alloc.TOTAL_MC.sum():,.0f}');c.metric('Unused TEU',f'{cap-alloc.ALLOCATED_TEU.sum():.1f}')
        st.caption('One shared TEU pool; continuous allocation; ignores weight, contracts, and multi-leg constraints unless the optional advanced scenario is used.')
        comparison=compare_forecast_allocation(scenario,cap)
        base_mc=comparison['baseline_mc'];optimized_mc=comparison['optimized_mc']
        xx,yy,zz=st.columns(3)
        xx.metric('Input-order baseline MC',f'USD {base_mc:,.0f}')
        yy.metric('Optimized MC',f'USD {optimized_mc:,.0f}')
        zz.metric('Scenario improvement',f'USD {optimized_mc-base_mc:+,.0f}')
        st.caption('Both policies use the same editable POD demand and MC/TEU scenario. Baseline accepts positive-MC cargo in CSV row order; LP uses divisible TEU in one shared pool. Neither is a validated carrier policy.')

    except Exception as e:st.error(f'Allocation input: {e}')
    with st.expander('POD model validation · walk-forward',expanded=False):
        if validation['status']=='ok':
            st.dataframe(validation['scores'],hide_index=True,use_container_width=True,column_config={'WAPE':st.column_config.NumberColumn(format='%.1%%')})
            st.caption(validation['warning'])
        else:st.info('Insufficient completed voyages for validation.')
    st.markdown('#### Multi-leg capacity · Explicit port rotation')
    st.caption('Define a hypothetical calling sequence starting at POL. Legs are derived from the rotation; no alternating LEG-1/2/3 assignment. This is not an actual vessel schedule.')
    origin_options=sorted(D['shipments'].loc[(D['shipments'].SVC==cs)&(D['shipments'].VOYAGE==cv),'POL'].astype(str).unique())
    origin=st.selectbox('Origin for scenario',origin_options if origin_options else ['MYPKG'],key='rot_origin')
    pods=scenario.POD.astype(str).tolist()
    default_rotation=' > '.join([origin]+[x for x in pods if x!=origin])
    rotation=st.text_input('Port rotation (use > between ports)',value=default_rotation,key=f'rotation_{cs}_{cv}')
    legpaths=None;legcap=None;legweight=None
    try:
        pathdata,legs=build_rotation_paths(scenario,origin,rotation)
        leg_cfg=pd.DataFrame({'LEG':legs,'CAPACITY_TEU':[float(cap)]*len(legs),
                              'WEIGHT_LIMIT_TON':[float(cap)*14]*len(legs)})
        with st.expander('Edit leg capacities / weights / POD weights',expanded=False):
            edited_legs=st.data_editor(leg_cfg,hide_index=True,key=f'legcfg4_{cs}_{cv}')
            weight_cfg=st.data_editor(pd.DataFrame({'POD':pathdata.POD,'TON_PER_TEU':[12.]*len(pathdata)}),hide_index=True,key=f'legweights4_{cs}_{cv}')
            use_weight=st.checkbox('Apply BWA limits',value=False,key='bwa_v4')
        legcap=dict(zip(edited_legs.LEG,pd.to_numeric(edited_legs.CAPACITY_TEU,errors='raise')))
        if any(not np.isfinite(x) or x<=0 for x in legcap.values()):raise ValueError('Leg capacity must be positive')
        legweight=dict(zip(edited_legs.LEG,pd.to_numeric(edited_legs.WEIGHT_LIMIT_TON,errors='raise'))) if use_weight else None
        if legweight is not None and any(not np.isfinite(x) or x<=0 for x in legweight.values()):raise ValueError('BWA must be positive')
        pathdata['TON_PER_TEU']=pd.to_numeric(weight_cfg.TON_PER_TEU,errors='raise').to_numpy()
        if not np.isfinite(pathdata.TON_PER_TEU).all() or (pathdata.TON_PER_TEU<0).any():raise ValueError('Invalid POD tonnage')
        legpaths=pathdata
        multi=allocate_multileg(pathdata,legs,legcap,legweight)
        ma,mb=st.columns(2)
        ma.metric('Multi-leg optimized MC',f"USD {multi.TOTAL_MC.sum():,.0f}")
        mb.metric('Allocated TEU',f"{multi.ALLOCATED_TEU.sum():,.1f}")
        st.dataframe(multi[['POD','LEGS','DEMAND_TEU','ALLOCATED_TEU','TOTAL_MC']],hide_index=True,use_container_width=True)
    except Exception as e:st.warning(f'Rotation scenario unavailable: {e}')
    st.markdown('#### Demand risk simulation')
    st.caption('Compares two allocation policies on the same synthetic demand draws; volatility is user-defined.')
    ra,rb=st.columns(2)
    spread=ra.slider('POD demand coefficient of variation',min_value=0.0,max_value=0.6,value=0.2,step=0.05)
    n_draws=rb.select_slider('Demand scenario draws',options=[200,500,1000],value=500)
    use_legs=st.checkbox('Use multi-leg rotation in Monte Carlo',value=False,disabled=legpaths is None)
    if st.button('Run linked Monte Carlo',key='run_linked_mc'):
        try:
            result=simulate_pod_allocation(scenario,cap,draws=n_draws,spread=spread,
                rotation_paths=legpaths if use_legs else None,
                leg_capacity=legcap if use_legs else None,
                leg_weight=legweight if use_legs else None)
            m1,m2,m3=st.columns(3)
            m1.metric('Expected baseline MC',f"USD {result['expected_baseline']:,.0f}")
            m2.metric('Expected optimized MC',f"USD {result['expected_optimized']:,.0f}")
            m3.metric('Expected uplift',f"USD {result['expected_uplift']:+,.0f}")
            st.line_chart(result['rows'][['BASELINE_MC','OPTIMIZED_MC']].reset_index(drop=True).rolling(30,min_periods=1).mean())
            st.caption(f"Optimized MC P10–P90: USD {result['p10_optimized']:,.0f} – {result['p90_optimized']:,.0f}. Scenario percentiles, NOT statistical confidence bounds. No price elasticity, denied demand or contract obligations modeled.")
        except Exception as e:st.error(f'Monte Carlo scenario: {e}')
    st.divider()
    st.subheader('Quote-level revenue decisions')
    st.caption('For quote-specific dynamic booking simulation, open Freight Pricing → Capacity-aware pricing.')
    with st.expander('Model assumptions and limitations',expanded=False):
        st.markdown("""**Capacity optimization:** scenario demand and MC, with optional multi-leg BSA/BWA constraints.

**Dynamic quote simulation:** time-dependent synthetic booking requests, empirical cargo composition, FCFS / MC threshold / dynamic bid-price proxy. No fixed low-early/high-late assumption.

**Limitations:** lifting is capacity-censored; no observed booking arrival history, cancellations, denied demand, price elasticity or contractual commitments. Simulated gains do not establish real-world improvement.

**Private use:** real carrier data should only be used in an approved private deployment.""")
    st.divider();st.subheader('Historical Commercial Performance (descriptive)')
    sh=D['shipments'].copy();sh['MONTH']=sh.DATE.dt.to_period('M').astype(str)
    grouped=sh.groupby('MONTH').apply(lambda d:pd.Series({'LIFTING_TEU':d.TEU.sum(),'WEIGHTED_OF':np.average(d.OF,weights=d.TEU) if d.TEU.sum()>0 else np.nan,'WEIGHTED_MC':np.average(d.MC3,weights=d.TEU) if d.TEU.sum()>0 else np.nan}),include_groups=False).reset_index()
    a,b,c=st.columns(3);a.metric('Total Lifting',f'{sh.TEU.sum():,.0f} TEU');b.metric('Weighted OF',f'${np.average(sh.OF,weights=sh.TEU):,.0f}');c.metric('Weighted MC',f'${np.average(sh.MC3,weights=sh.TEU):,.0f}')
    st.line_chart(grouped.set_index('MONTH')[['LIFTING_TEU']]);st.line_chart(grouped.set_index('MONTH')[['WEIGHTED_OF','WEIGHTED_MC']])
    st.caption('Historical association only, not a causal price-elasticity estimate.')
if page == PAGES[4]:
    st.markdown('<div class="page-heading"><h2>Demo Data</h2><p>Browse and download sample datasets.</p></div>', unsafe_allow_html=True)
    st.info('Public demo: downloads only. Use a company-approved private deployment for confidential data.')
    dataset = st.selectbox('Dataset', list(REQUIRED), key='workspace_dataset')
    data = D[dataset]
    a, b = st.columns(2)
    a.metric('Records', f'{len(data):,}')
    b.metric('Fields', str(len(data.columns)))
    st.dataframe(data.head(100), hide_index=True, use_container_width=True)
    st.download_button('Download sample CSV', data.head(150).to_csv(index=False).encode('utf-8'),
                       file_name=f'{dataset}_sample.csv', mime='text/csv')
    st.caption('The public version does not accept uploads. Input schemas and model assumptions are documented in README.md.')
