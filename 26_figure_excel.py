import json, xlsxwriter
D=json.load(open('results/figure_1.json')); wb=xlsxwriter.Workbook('figures/Figure_1.xlsx'); s=wb.add_worksheet('Data'); b=wb.add_format({'bold':1}); n1=wb.add_format({'num_format':'0.0'})
s.write_row(0,0,['Questions asked, no.','Fixed length, same decision, %'],b); s.write_row(0,3,['Questions asked, mean no.','Adaptive length, same decision, %','Stopping limit, %'],b); s.set_column(0,5,28)
for i,(k,v) in enumerate(D['fixed'],1): s.write(i,0,k); s.write(i,1,v,n1)
for i,(x,y,a) in enumerate(D['adaptive'],1): s.write(i,3,x,n1); s.write(i,4,y,n1); s.write(i,5,a*100)
m=len(D['fixed']); c=wb.add_chart({'type':'scatter','subtype':'straight_with_markers'}); F=lambda z,**k:{'name':'Arial','size':z,'color':'#222222',**k}
lab=[{'value':f"{y:.1f}% ({a*100:.0f}% limit)"} for x,y,a in D['adaptive']]
c.add_series({'name':'Adaptive length','categories':['Data',1,3,3,3],'values':['Data',1,4,3,4],'line':{'color':'#1f6fd1','width':2.25},'marker':{'type':'square','size':9,'fill':{'color':'#1f6fd1'},'border':{'color':'#1f6fd1'}},'data_labels':{'value':True,'custom':lab,'position':'left','font':F(10)}})
c.add_series({'name':'Fixed length','categories':['Data',1,0,m,0],'values':['Data',1,1,m,1],'line':{'color':'#77777a','width':2.25},'marker':{'type':'circle','size':6,'fill':{'color':'#77777a'},'border':{'color':'#77777a'}}})
c.set_x_axis({'name':'Questions asked, mean no.','min':0,'max':21,'major_unit':3,'name_font':F(12,bold=False),'num_font':F(11),'num_format':'0','major_gridlines':{'visible':False},'line':{'color':'#8a8a86'}})
c.set_y_axis({'name':'Same decision as 21 questions, %','min':86,'max':100,'major_unit':2,'num_format':'0','name_font':F(12,bold=False),'num_font':F(11),'major_gridlines':{'visible':True,'line':{'color':'#e4e4e2','width':.75}},'line':{'none':True}})
c.set_legend({'position':'top','font':F(11)}); c.set_title({'none':True}); cs=wb.add_chartsheet('Figure 1'); cs.set_chart(c); cs.set_landscape(); cs.set_paper(1); cs.activate(); wb.close()
