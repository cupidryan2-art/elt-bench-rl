-- One row per train (data_model.yaml: trains). Flags are 1/0; counts default to 0.
with cars as (
    select * from {{ source('raw', 'cars') }}
),

train as (
    select * from {{ source('raw', 'train') }}
),

per_train as (
    select
        train_id,
        count(*) as n_cars,
        sum(case when len = 'long' then 1 else 0 end) as n_long_cars,
        max(case when position = 3 and sides = 'double' then 1 else 0 end) as double_in_3rd,
        max(case when position = 1 and shape = 'rectangle' then 1 else 0 end) as rect_head,
        sum(case when roof = 'none' then 1 else 0 end) as n_open_roof
    from cars
    group by train_id
)

select
    t.id as train_id,
    t.direction,
    case when t.direction = 'east' and coalesce(p.n_cars, 0) < 4 then 1 else 0 end
        as run_east_and_has_less_than_4_cars,
    case when coalesce(p.n_long_cars, 0) > 2 then 1 else 0 end as has_more_than_2_long_cars,
    coalesce(p.double_in_3rd, 0) as has_double_sided_cars_in_3rd_position,
    coalesce(p.rect_head, 0) as has_rectangular_shaped_head_cars,
    coalesce(p.n_open_roof, 0) as number_of_open_roof_car
from train as t
left join per_train as p on p.train_id = t.id
