from pathlib import Path
import streamlit as st
import wntr
import numpy as np
import tempfile
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

st.set_page_config(page_icon="💧",page_title='KLE Campus Water Digital Twin',layout='wide')
st.markdown("""<style>
 .stApp {background:#f4f8fc;color:#17324d;}
[data-testid="stSidebar"] {background:#eaf2fa;border-right:1px solid #d5e2ef;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top:2rem;max-width:1500px;}
[data-testid="stMetric"] {background:white;border:1px solid #dce7f0;border-top:3px solid #2196b8;border-radius:14px;padding:18px;box-shadow:0 4px 14px #183b5610;}
[data-testid="stMetricValue"] {color:#075985;font-weight:700;}
[data-testid="stMetricLabel"] {color:#475569;}
h1,h2,h3 {color:#17324d;}
[data-baseweb="tab-list"] {gap:12px;background:#eaf2fa;border-radius:12px;padding:8px;}
[data-baseweb="tab"] {color:#334155;}
[data-baseweb="tab"][aria-selected="true"] {color:#0369a1;}
.hero {background:linear-gradient(110deg,#ffffff,#e1f3fc);border:1px solid #cbdfea;border-left:6px solid #0284c7;border-radius:18px;padding:28px 32px;margin-bottom:22px;box-shadow:0 4px 16px #183b560c;}
.hero h1 {font-size:2.35rem;margin:8px 0;color:#123653;letter-spacing:-1px;}
.eyebrow {color:#087e9b;font-size:12px;font-weight:700;letter-spacing:2px;}
.hero p {color:#486581;margin:0;}
</style>""",unsafe_allow_html=True)
st.markdown("""<div class="hero"><div class="eyebrow">KLE TECHNOLOGICAL UNIVERSITY · HUBBALLI</div><h1>Campus Water Digital Twin</h1><p>SMART WATER OPERATIONS &nbsp; / &nbsp; SENIOR DESIGN PROJECT &nbsp; / &nbsp; SIMULATION MODE</p></div>""",unsafe_allow_html=True)
import plotly.io as pio
pio.templates.default='plotly_white'
def polished(fig):
    fig.update_layout(paper_bgcolor='#ffffff',plot_bgcolor='#ffffff',font=dict(color='#334155'),margin=dict(l=30,r=25,t=45,b=30),colorway=['#0d9488','#2563eb','#d97706','#7c3aed'])
    return fig
ROOT=Path(__file__).resolve().parent
MODEL=ROOT/'KLE_AsBuilt_4Zone_Optimized.inp'
if not MODEL.exists():
    st.error('Place KLE_AsBuilt_4Zone_Optimized.inp in the same folder as this Python file.')
    st.stop()
ZONE_CONFIG={'A':('Mech Circle Zone',[(8,12),(14,16),(19,22)],'#0d9488'),'B':('Boys Hostels Zone',[(6,9),(17,20)],'#d97706'),'C':('Central Library Zone',[(10,14),(16,19)],'#2563eb'),'D':('Girls Hostels Zone',[(4,7),(15,18)],'#db2777')}
base=ROOT/'KLE_AsBuilt_Master.inp'
mode=st.sidebar.radio('Water Supply System',['Proposed Water Supply System','Existing Water Supply System','Custom schedule trial'])
MODEL=base if mode=='Existing Water Supply System' else MODEL
factor=st.sidebar.selectbox('Demand scenario',[1.0,1.1,1.2],format_func=lambda x:f'{x:.0%} of normal demand')
windows={z:tuple(h for a,b in v[1] for h in range(a,b)) for z,v in ZONE_CONFIG.items()}
if mode=='Custom schedule trial':
    MODEL=base
    for z,(name,_,_) in ZONE_CONFIG.items():
        windows[z]=tuple(st.sidebar.multiselect(name+' priority hours',list(range(24)),default=list(windows[z]),format_func=lambda h:f'{h:02d}:00'))
    smooth=st.sidebar.slider('Smoothing',0.,.3,.1,.05)
    boost=st.sidebar.slider('Priority boost',0.,.15,.05,.01)
else: smooth,boost=.1,.05
scenario=st.sidebar.radio('Supply scenario',['Normal','HDMC interruption'])
start=st.sidebar.slider('Outage start hour',0,23,5) if scenario!='Normal' else 0
length=st.sidebar.slider('Outage duration (hours)',1,6,3) if scenario!='Normal' else 0
@st.cache_data(show_spinner='Running EPANET simulation...',max_entries=4)
def simulate(path,stamp,factor,mode,windows,smooth,boost,start,length):
    from wntr.network.controls import Control, ControlAction, ValueCondition, SimTimeCondition, AndCondition, Rule
    w=wntr.network.WaterNetworkModel(path)
    if mode=='Existing Water Supply System':
        # Assumed conventional scenario: unregulated PRVs, coincident demand, original refill controls.
        for name in list(w.control_name_list):
            if 'VALVE' in str(w.get_control(name)).upper():
                w.remove_control(name)
        for _,valve in w.valves():
            valve.initial_setting=500.0
            valve.initial_status=wntr.network.LinkStatus.Active
        common=np.asarray(w.get_pattern('1').multipliers,dtype=float)
        for name,pat in w.patterns():
            if name.startswith('STAG_'):
                old=np.asarray(pat.multipliers,dtype=float)
                pat.multipliers=common*old.sum()/common.sum()
    if mode=='Custom schedule trial':
        for name,pat in w.patterns():
            if name.startswith('STAG_') and name.split('_')[1] in windows:
                old=np.asarray(pat.multipliers,dtype=float); z=name.split('_')[1]
                new=((1-smooth)*old+smooth*old.mean())*np.array([1+boost if h in windows[z] else 1-boost for h in range(24)])
                pat.multipliers=new*old.sum()/new.sum()
        w.remove_control('control 11')
        w.add_control('Refill4',Control(ValueCondition(w.get_node('1'),'level','<',4.),ControlAction(w.get_link('INLET'),'status',wntr.network.LinkStatus.Open),priority=3))
    w.options.time.duration=86400 if not length else 172800
    w.options.hydraulic.demand_multiplier=factor
    w.options.quality.parameter='NONE'
    if length:
        # Higher priority closure throughout outage; no unconditional reopen.
        cond=AndCondition(SimTimeCondition(w,'>=',start*3600),SimTimeCondition(w,'<',(start+length)*3600))
        w.add_control('HDMC_outage',Rule(cond,ControlAction(w.get_link('INLET'),'status',wntr.network.LinkStatus.Closed),priority=6))
    with tempfile.TemporaryDirectory() as tmp:
        r=wntr.sim.EpanetSimulator(w).run_sim(file_prefix=str(Path(tmp)/'run'),convergence_error=True)
    t=r.node['pressure'].index
    if t[-1]!=w.options.time.duration: raise RuntimeError('Incomplete simulation')
    e=wntr.metrics.expected_demand(w,start_time=0,end_time=int(t[-1]),timestep=int(w.options.time.report_timestep))[w.junction_name_list].loc[t]
    return r.node['pressure'],r.link['flowrate'],r.link['velocity'],r.link['setting'],r.link['status'],r.node['demand'][w.junction_name_list],e,[(n,str(c)) for n,c in w.controls()]
wn=wntr.network.WaterNetworkModel(str(MODEL))
try: p,q,v,settings,status,actual,expected,controls=simulate(str(MODEL),MODEL.stat().st_mtime,factor,mode,windows,smooth,boost,start,length)
except Exception as exc:
    st.exception(exc); st.stop()
served=actual.clip(lower=0).clip(upper=expected.clip(lower=0))
dn=expected.columns[expected.max()>0].tolist()
zones={z:[n for n,j in wn.junctions() if str(j.demand_timeseries_list[0].pattern_name).startswith('STAG_'+z+'_')] for z in ZONE_CONFIG}
trigger=2 if mode=='Existing Water Supply System' else 4
st.sidebar.caption('Virtual simulation only; no physical valve connection.')
if mode=='Existing Water Supply System':
    st.warning('Existing system is an assumed conventional-operation scenario: PRVs effectively wide open, coincident demand peaks and 2 m refill trigger. Not measured field defects.')
step=int(p.index[1]-p.index[0])
if 'selected_clock' not in st.session_state: st.session_state.selected_clock=0
if st.session_state.selected_clock>int(p.index[-1]): st.session_state.selected_clock=0
clock=st.sidebar.slider('Simulation time (seconds)',0,int(p.index[-1]),st.session_state.selected_clock,step=1)
st.session_state.selected_clock=clock
idx=int(p.index[p.index.searchsorted(clock,side='right')-1])
st.sidebar.caption(f'Simulation clock: {clock//3600:02d}:{clock%3600//60:02d}:{clock%60:02d} | Hydraulic sample: {idx} s')
j=wn.junction_name_list; current=p.loc[idx,j]; level=float(p.loc[idx,'1']); main=float(q.loc[idx,'1'])*1000
inlet=wn.get_link('INLET'); sign=1 if inlet.end_node_name=='1' else -1
cols=st.columns(4)
cols[0].metric('Minimum junction pressure',f'{current.min():.2f} m')
cols[1].metric('Maximum junction pressure',f'{current.max():.2f} m')
cols[2].metric('Tank depth',f'{level:.2f} m')
cols[3].metric('Main flow',f'{main:.2f} L/s')
if (current[dn]<21).any() or (current>40).any(): st.warning(f'Pressure alert: {(current[dn]<21).sum()} demand nodes below 21 m; {(current>40).sum()} junctions above 40 m.')
else: st.success('Demand-node minimum and junction maximum within adopted targets at selected time.')
if level<trigger-.01: st.warning(f'Tank below refill trigger ({trigger} m).')
if level>4.8: st.info('Tank above refill stop target (4.8 m).')
st.markdown('### Operations overview')
a,b=st.columns([1,2])
with a:
    gauge=go.Figure(go.Indicator(mode='gauge+number',value=level,number={'suffix':' m','valueformat':'.2f'},title={'text':'Overhead tank'},gauge={'axis':{'range':[0,5]},'bar':{'color':'#0d9488'},'steps':[{'range':[0,trigger],'color':'#fee2e2'},{'range':[trigger,4.8],'color':'#dbeafe'},{'range':[4.8,5],'color':'#fef3c7'}],'threshold':{'line':{'color':'#d97706','width':3},'value':trigger}}))
    gauge.update_layout(height=260)
    st.plotly_chart(polished(gauge),use_container_width=True,theme=None)
with b:
    trend=go.Figure()
    trend.add_scatter(x=p.index/3600,y=p[j].min(axis=1),name='Minimum pressure',line={'color':'#0d9488'})
    trend.add_scatter(x=p.index/3600,y=p[j].max(axis=1),name='Maximum pressure',line={'color':'#2563eb'})
    trend.add_hrect(y0=21,y1=40,fillcolor='#0d9488',opacity=.08,line_width=0)
    trend.add_vline(x=idx/3600,line_dash='dot',line_color='#d97706')
    trend.update_layout(title='24-hour pressure envelope',height=260,xaxis_title='Elapsed hours',yaxis_title='Pressure (m)',legend=dict(orientation='h'))
    st.plotly_chart(polished(trend),use_container_width=True,theme=None)
st.subheader('Four-zone scheduling')
if mode=='Existing Water Supply System': st.caption('Baseline demand patterns; optimized priority windows are not applied.')
else: st.caption('Priority windows redistribute modeled demand, not physical valve closures.')
for col,(z,(name,_,color)) in zip(st.columns(4),ZONE_CONFIG.items()):
    ns=zones[z]; req=expected[ns].sum(axis=1); got=served[ns].sum(axis=1)
    with col:
        st.markdown(f'**{name}**')
        st.metric('Requested flow',f'{req.loc[idx]*1000:.2f} L/s')
        st.metric('Minimum pressure',f'{p.loc[idx,ns].min():.2f} m')
        st.metric('Total Demand',f'{req.loc[req.index<86400].sum()*step:.2f} m³')
        st.caption('Priority period' if mode!='Existing Water Supply System' and (idx//3600)%24 in windows[z] else 'Normal period')
        st.caption(f'Served now: {100*got.loc[idx]/req.loc[idx]:.2f}%' if req.loc[idx]>0 else 'No requested demand')
fig=go.Figure()
for z,(name,_,color) in ZONE_CONFIG.items():
    ns=zones[z]; fig.add_scatter(x=expected.index/3600,y=expected[ns].sum(axis=1)*1000,name=name,line=dict(color=color))
fig.add_vline(x=idx/3600,line_dash='dot'); fig.update_layout(title='Zone requested flow',xaxis_title='Elapsed hours',yaxis_title='L/s')
st.plotly_chart(polished(fig),use_container_width=True)
if mode!='Existing Water Supply System':
    fig=go.Figure(go.Heatmap(z=[[int(h in windows[z]) for h in range(24)] for z in ZONE_CONFIG],x=list(range(24)),y=[v[0] for v in ZONE_CONFIG.values()],colorscale=[[0,'#e2e8f0'],[1,'#0d9488']],showscale=False,zmin=0,zmax=1))
    fig.update_layout(title='Priority schedule (teal = priority)',xaxis_title='Hour of day',height=250); st.plotly_chart(polished(fig),use_container_width=True)
tabs=st.tabs(['Network explorer','Virtual sensors','Smart controls','Validation & results','Existing vs Proposed'])
with tabs[0]:
    fig=go.Figure(); xs=[];ys=[]
    for _,link in wn.links():
        a=link.start_node.coordinates;b=link.end_node.coordinates
        xs.extend([a[0],b[0],None]);ys.extend([a[1],b[1],None])
    fig.add_trace(go.Scatter(x=xs,y=ys,mode='lines',line=dict(color='#94a3b8',width=2),hoverinfo='skip',name='Links'))
    # Geographic ring colours: independent of hydraulic scheduling labels.
    map_zones = {'A': ('Boys Hostels Zone', '#0000FF'), 'B': ('Girls Hostels Zone', '#000000'), 'C': ('Central Library Zone', '#FF0000'), 'D': ('Mech Circle Zone', '#FFFF00')}
    for z,(name,color) in map_zones.items():
        ns=zones[z]
        fig.add_scatter(x=[wn.get_node(n).coordinates[0] for n in ns],y=[wn.get_node(n).coordinates[1] for n in ns],mode='markers',text=ns,marker=dict(size=19,color='rgba(255,255,255,0)',symbol='circle',line=dict(color=color,width=3.5)),name=name,hoverinfo='skip')
    fig.add_trace(go.Scatter(x=[wn.get_node(n).coordinates[0] for n in j],y=[wn.get_node(n).coordinates[1] for n in j],mode='markers',text=j,customdata=current.values,hovertemplate='Node %{text}<br>Pressure %{customdata:.2f} m<extra></extra>',marker=dict(size=9,color=current.values,colorscale=[[0,'#dc2626'],[.35,'#d97706'],[.55,'#0d9488'],[1,'#2563eb']],cmin=15,cmax=45,colorbar=dict(title='Pressure (m)',x=1.02,y=.5,len=.82,thickness=18,tickformat='.2f')),name='Junctions'))
    for names,label in [(wn.tank_name_list,'Tank'),(wn.reservoir_name_list,'Reservoir')]:
        fig.add_trace(go.Scatter(x=[wn.get_node(n).coordinates[0] for n in names],y=[wn.get_node(n).coordinates[1] for n in names],text=names,mode='markers+text',marker=dict(size=15,symbol='diamond'),name=label))
    fig.update_yaxes(scaleanchor='x',scaleratio=1);fig.update_layout(height=600,xaxis=dict(visible=False),yaxis=dict(visible=False))
    fig=polished(fig); fig.update_layout(height=700,margin=dict(l=20,r=100,t=35,b=125),legend=dict(orientation='h',x=0,y=-.10,xanchor='left',yanchor='top',font=dict(size=12)))
    st.plotly_chart(fig,use_container_width=True,theme=None);st.caption('Node outer rings: black = Girls Hostels; red = Central Library; yellow = Mech Circle; blue = Boys Hostels. Inner dots show pressure. Hydraulic demand and scheduling groups are unchanged.')
with tabs[1]:
    sensors={'PS01 Zone A':'8','PS02 Zone B':'27','PS03 Zone C':'41','PS04 Zone D':'57','PS05 Node 10':'10','PS06 Node 14':'14'}
    data=pd.DataFrame({k:p[n] for k,n in sensors.items() if n in p});data['FS01 Main flow L/s']=q['1']*1000;data['FS02 Refill flow L/s']=q['INLET']*1000*sign;data['LS01 Tank depth m']=p['1'];data.index.name='Elapsed seconds'
    for group in [list(data.columns)[:3],list(data.columns)[3:6],list(data.columns)[6:]]:
        for col,k in zip(st.columns(3),group):
            value=float(data.loc[idx,k]); col.metric(k,f'{value:.2f}', 'Review' if k.startswith('PS') and not 21<=value<=40 else None,delta_color='off')
    st.dataframe(data.loc[[idx]].T.rename(columns={idx:'Current reading'}).style.format(precision=2))
    n=st.selectbox('Select junction',j); stride=max(1,len(p)//5000)
    def chart(series,label):
        fig=px.line(x=series.index[::stride]/3600,y=series.iloc[::stride],labels={'x':'Elapsed hours','y':label});st.plotly_chart(polished(fig),use_container_width=True,theme=None)
    chart(p[n],'Pressure (m)');chart(data['FS01 Main flow L/s'],'Main flow (L/s)')
with tabs[2]:
    valves=[n for n in wn.valve_name_list if n in settings.columns]
    st.dataframe(pd.DataFrame({'Valve setting':settings.loc[idx,valves],'Status code':status.loc[idx,valves]}).style.format({'Valve setting':'{:.2f}','Status code':'{:.0f}'}))
    st.write('Configured model controls')
    for name,control in controls: st.text(f'{name}: {control}')
    st.caption('Controls are simulated by EPANET, not connected to physical valves.')
with tabs[3]:
    st.subheader('Instantaneous validation')
    st.caption(f'Clock: {clock//3600:02d}:{clock%3600//60:02d}:{clock%60:02d} | Hydraulic sample: {idx} s (held until next calculated sample)')
    requested_now=float(expected.loc[idx].sum()); served_now=float(served.loc[idx].sum())
    ratio=served_now/requested_now if requested_now>0 else 1.0
    metrics=[('Minimum demand pressure',f'{current[dn].min():.2f} m'),('Maximum junction pressure',f'{current.max():.2f} m'),('Maximum pipe velocity',f'{v.loc[idx,wn.pipe_name_list].abs().max():.2f} m/s'),('Tank depth',f'{level:.2f} m'),('Requested flow',f'{requested_now*1000:.2f} L/s'),('Demand satisfaction',f'{ratio*100:.2f}%'),('Nodes below 21 m',int((current[dn]<21).sum())),('Nodes above 40 m',int((current>40).sum())),('Negative pressure nodes',int((current<0).sum()))]
    for i in range(0,len(metrics),3):
        for col,(label,value) in zip(st.columns(3),metrics[i:i+3]): col.metric(label,value)
    now_ok=current[dn].min()>=21 and current.max()<=40 and current.min()>=0 and ratio>=.9999
    (st.success if now_ok else st.warning)('Instantaneous checks: '+('PASS' if now_ok else 'FAIL'))
    st.subheader('Overall simulation validation')
    summary={'Minimum pressure (m)':f'{p[dn].min().min():.2f}','Maximum pressure (m)':f'{p[j].max().max():.2f}','Nodes below 21 m':int((p[dn].min()<21).sum()),'Nodes above 40 m':int((p[j].max()>40).sum()),'Maximum pipe velocity (m/s)':f'{v[wn.pipe_name_list].abs().max().max():.2f}','Minimum tank depth (m)':f"{p['1'].min():.2f}",'Maximum tank depth (m)':f"{p['1'].max():.2f}"}
    st.table(pd.DataFrame(list(summary.items()),columns=['Parameter','Result']))
    for filename in ['Final_Digital_Twin_Validation.csv','Network_Capacity_Analysis.csv','Zone_Hourly_Demand.csv','Optimized_Staggered_Demand.csv']:
        path=ROOT/filename
        if path.exists():
            st.subheader(path.stem.replace('_',' '));st.dataframe(pd.read_csv(path).style.format(precision=2));st.download_button('Download '+filename,path.read_bytes(),filename,'text/csv')
    st.caption('Saved CSV analyses may use different timesteps or model variants; see their original validation runs. Virtual readings are simulated, not live field measurements.')

    req=expected.iloc[:-1].sum().sum()*step; delivered=served.iloc[:-1].sum().sum()*step
    st.metric('Demand satisfaction (capped)',f'{100*delivered/req:.2f}%')
    st.metric('Peak requested flow',f'{expected.sum(axis=1).max()*1000:.2f} L/s')
    st.metric('Inlet status changes',int(status['INLET'].ne(status['INLET'].shift()).sum()-1))
    ok=p[dn].min().min()>=21 and p[j].max().max()<=40 and p[j].min().min()>=0 and delivered/req>=.9999
    (st.success if ok else st.warning)('Pressure and demand checks: '+('PASS' if ok else 'FAIL'))
    if length:
        mask=(expected.index>=start*3600)&(expected.index<(start+length)*3600)
        er=expected.loc[mask].sum().sum()*step; ar=served.loc[mask].sum().sum()*step
        st.metric('Outage-window demand satisfaction',f'{100*ar/er:.2f}%')
        st.write('Inlet closed at every reported outage sample:',bool((status.loc[mask,'INLET']==0).all()))
with tabs[4]:
    st.subheader('Existing vs Proposed — synchronized hydraulic comparison')
    st.info('Same network geometry, daily demand and supply scenario. Existing: assumed coincident demand, PRVs effectively wide open and 2 m refill. Proposed: uploaded optimized model with 4 m refill. Results are simulated, not field measurements.')
    velocity_limit=st.number_input('Adopted upper velocity limit (m/s)',min_value=0.1,max_value=5.0,value=2.0,step=0.1,format='%.2f')
    low_velocity=st.number_input('Low velocity advisory (m/s)',min_value=0.0,max_value=0.5,value=0.3,step=0.05,format='%.2f')
    show_ids=st.checkbox('Show affected node and pipe IDs',value=True)
    st.caption('Low velocity is an advisory, not proof of a defect; closed pipes are excluded. Readings are held between hydraulic samples.')
    datasets=[]
    for label,path in [('Existing',base),('Proposed',ROOT/'KLE_AsBuilt_4Zone_Optimized.inp')]:
        try:
            result=simulate(str(path),path.stat().st_mtime,factor,label+' Water Supply System',windows,.1,.05,start,length)
        except Exception as exc:
            st.error(f'{label} simulation failed: {exc}')
            break
        datasets.append(result)
    if len(datasets)==2:
        rows=[]; charts=[go.Figure() for _ in range(3)]
        for col,label,result,color in zip(st.columns(2),['Existing','Proposed'],datasets,['#dc2626','#15803d']):
            pp,qq,vv,ss,stat,aa,ee,cc=result
            sample=pp.index[max(0,pp.index.searchsorted(clock,side='right')-1)]
            demand_nodes=ee.columns[ee.max()>0]; pj=pp[j]; pdm=pp[demand_nodes]; vel=vv[wn.pipe_name_list].abs(); tank=pp['1']; got=aa.clip(lower=0).clip(upper=ee.clip(lower=0))
            req=ee.iloc[:-1].sum().sum(); satisfaction=100*got.iloc[:-1].sum().sum()/req
            now=pj.loc[sample]; low=int((pdm.loc[sample]<21).sum()); high=int((now>40).sum()); fast=int((vel.loc[sample]>velocity_limit).sum())
            with col:
                st.markdown('### '+label+' Water Supply System')
                st.metric('Minimum demand pressure',f'{pdm.loc[sample].min():.2f} m')
                st.metric('Maximum pressure',f'{now.max():.2f} m')
                st.metric('Maximum velocity',f'{vel.loc[sample].max():.2f} m/s')
                st.metric('Tank depth',f'{tank.loc[sample]:.2f} m')
                st.metric('Inlet status','Closed' if stat.loc[sample,'INLET']==0 else 'Open')
                for bad,msg in [(low or high,f'Pressure violations: {low} low / {high} high'),(fast,f'Pipes above velocity limit: {fast}'),(tank.loc[sample]<3.99,'Tank below 4 m reserve target')]:
                    (st.warning if bad else st.success)(msg if bad else msg.replace('Tank below 4 m reserve target','Tank reserve adequate'))
                slow=(vel.loc[sample]<low_velocity)&(stat.loc[sample,wn.pipe_name_list]!=0)
                slow.loc['INLET']=False
                fast_mask=vel.loc[sample]>velocity_limit
                faults=[]
                for n,x in now.items():
                    issue='Negative pressure' if x<0 else 'Low pressure' if n in demand_nodes and x<21 else 'High pressure' if x>40 else ''
                    if issue: faults.append({'ID':'Node '+n,'Warning':issue,'Reading':f'{x:.2f} m'})
                for n,x in vel.loc[sample].items():
                    if fast_mask[n] or slow[n]: faults.append({'ID':'Pipe '+n,'Warning':'High velocity' if fast_mask[n] else 'Low velocity advisory','Reading':f'{x:.2f} m/s'})
                if tank.loc[sample]<3.99: faults.append({'ID':'Tank 1','Warning':'Below proposed reserve','Reading':f'{tank.loc[sample]:.2f} m'})
                st.metric('Active warnings and advisories',len(faults))
                st.caption(f'Hydraulic sample: {sample} s | Low velocity advisories: {int(slow.sum())}')
                fig=go.Figure()
                for n,link in wn.links():
                    a,b=link.start_node.coordinates,link.end_node.coordinates
                    excess=n in fast_mask.index and fast_mask[n]
                    sluggish=n in slow.index and slow[n]
                    hue='#dc2626' if excess else '#eab308' if sluggish else '#16a34a' if n in vel.columns else '#94a3b8'
                    detail=f'Pipe {n}: {vel.loc[sample,n]:.2f} m/s' if n in vel.columns else f'Link {n}'
                    fig.add_scatter(x=[a[0],(a[0]+b[0])/2,b[0]],y=[a[1],(a[1]+b[1])/2,b[1]],mode='lines+text' if show_ids and (excess or sluggish) else 'lines',text=['',n,''],textfont=dict(color=hue,size=10),line=dict(color=hue,width=5 if excess or sluggish else 2),showlegend=False,hovertext=detail,hoverinfo='text')
                for z,c in {'A':'#0000FF','B':'#000000','C':'#FF0000','D':'#FFFF00'}.items():
                    ns=zones[z]; fig.add_scatter(x=[wn.get_node(n).coordinates[0] for n in ns],y=[wn.get_node(n).coordinates[1] for n in ns],mode='markers',marker=dict(size=21,color='rgba(0,0,0,0)',line=dict(color=c,width=2)),showlegend=False,hoverinfo='skip')
                bad=[x<0 or (x<21 and n in demand_nodes) or x>40 for n,x in now.items()]
                fig.add_scatter(x=[wn.get_node(n).coordinates[0] for n in j],y=[wn.get_node(n).coordinates[1] for n in j],mode='markers+text' if show_ids else 'markers',text=[n if flag else '' for n,flag in zip(j,bad)],textposition='top center',customdata=[[n,float(now[n])] for n in j],hovertemplate='Node %{customdata[0]}: %{customdata[1]:.2f} m<extra></extra>',marker=dict(size=[15 if flag else 8 for flag in bad],symbol=['diamond' if flag else 'circle' for flag in bad],color=['#7f1d1d' if x<0 else '#dc2626' if x<21 and n in demand_nodes else '#f59e0b' if x>40 else '#16a34a' for n,x in now.items()]),showlegend=False)
                fig.update_yaxes(scaleanchor='x',visible=False);fig.update_xaxes(visible=False);fig.update_layout(height=520)
                st.plotly_chart(polished(fig),use_container_width=True,key='compare_map_'+label)
                if faults:
                    st.dataframe(pd.DataFrame(faults),hide_index=True,use_container_width=True)
                else: st.success('No active warnings under selected criteria.')
            rows.append({'System':label,'Daily requested (m³)':ee.loc[ee.index<86400].sum().sum()*step,'Minimum pressure (m)':pdm.min().min(),'Maximum pressure (m)':pj.max().max(),'Nodes below 21 m':int((pdm.min()<21).sum()),'Nodes above 40 m':int((pj.max()>40).sum()),'Peak velocity (m/s)':vel.max().max(),'Pipes above limit':int((vel.max()>velocity_limit).sum()),'Minimum tank depth (m)':tank.min(),'Hours below 4 m reserve':float((tank.iloc[:-1]<3.99).sum()*step/3600),'Demand satisfaction (%)':satisfaction,'Peak demand (L/s)':ee.sum(axis=1).max()*1000})
            for fig,series in zip(charts,[pdm.min(axis=1),pj.max(axis=1),vel.max(axis=1)]):
                fig.add_scatter(x=series.index/3600,y=series.values,name=label,line=dict(color=color))
        st.caption('Map: red inner dots = low demand-node pressure; orange = high pressure; green = no pressure violation. Red pipes exceed the selected velocity limit; yellow pipes have low velocity advisories; green pipes have no flagged velocity issue (closed pipes excluded from low velocity checks). Outer rings retain geographic zone colours; hydraulic groups are unchanged.')
        st.subheader('Overall comparison')
        table=pd.DataFrame(rows).set_index('System').T
        st.dataframe(table.style.format(precision=2),use_container_width=True)
        st.download_button('Download comparison CSV',table.to_csv(),'Existing_Proposed_Comparison.csv','text/csv')
        for fig,title,limit in zip(charts,['Minimum demand pressure (m)','Maximum junction pressure (m)','Maximum pipe velocity (m/s)'],[21,40,velocity_limit]):
            fig.add_hline(y=limit,line_dash='dash',line_color='#64748b');fig.add_vline(x=clock/3600,line_dash='dot');fig.update_layout(title=title,xaxis_title='Elapsed hours',height=330)
            st.plotly_chart(polished(fig),use_container_width=True,key='compare_'+title)
        st.caption('The 4 m reserve is a proposed operating target, not a statutory minimum. Velocity violations depend on the selected threshold. A scenario may pass or fail either system; no defects are forced into the results.')
