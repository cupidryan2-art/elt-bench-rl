select
    s.station_id,
    s.name,
    s.region,
    s.elevation_m,
    count(*) as num_readings,
    round(avg(r.temp_c), 3) as avg_temp_c,
    max(r.temp_c) as max_temp_c,
    count(*) filter (where r.is_rainy) as rainy_days,
    count(*) filter (where r.temp_c is null) as missing_temp_readings
from raw.stations s
join {{ ref('daily_readings') }} r on r.station_id = s.station_id
group by s.station_id, s.name, s.region, s.elevation_m
