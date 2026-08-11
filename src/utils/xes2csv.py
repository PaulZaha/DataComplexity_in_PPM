import pm4py

log = pm4py.read_xes('hospitalbilling.xes')
df = pm4py.convert_to_dataframe(log)
print(df)

df.to_csv('hospitalbilling.csv')