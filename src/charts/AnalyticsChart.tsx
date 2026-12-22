import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';

export type AnalyticsSeries = { key: string; label: string; color: string };

type Props = {
  data: any[];
  xKey: string;
  series: AnalyticsSeries[];
  kind?: 'bar' | 'line';
  percent?: boolean;
  allowDecimals?: boolean;
};

export default function AnalyticsChart({ data, xKey, series, kind = 'bar', percent = false, allowDecimals = true }: Props) {
  const common = (
    <>
      <CartesianGrid strokeDasharray="3 3" stroke="#343640" />
      <XAxis dataKey={xKey} tick={{ fontSize: 9, fill: '#9ca3b4' }} />
      <YAxis
        allowDecimals={allowDecimals}
        domain={percent ? [0, 100] : undefined}
        unit={percent ? '%' : undefined}
        width={percent ? 40 : 34}
        tick={{ fontSize: 9, fill: '#9ca3b4' }}
      />
      <Tooltip
        contentStyle={{ background: '#20222a', border: '1px solid #41434d', borderRadius: 8, color: '#eef0f5' }}
        labelStyle={{ color: '#eef0f5' }}
      />
    </>
  );

  return (
    <ResponsiveContainer width="100%" height={190}>
      {kind === 'line' ? (
        <LineChart data={data} accessibilityLayer>
          {common}
          {series.map((item) => (
            <Line key={item.key} type="monotone" dataKey={item.key} name={item.label} stroke={item.color} strokeWidth={2} dot={false} />
          ))}
        </LineChart>
      ) : (
        <BarChart data={data} accessibilityLayer>
          {common}
          {series.map((item) => (
            <Bar key={item.key} dataKey={item.key} name={item.label} fill={item.color} radius={[4, 4, 0, 0]} />
          ))}
        </BarChart>
      )}
    </ResponsiveContainer>
  );
}
