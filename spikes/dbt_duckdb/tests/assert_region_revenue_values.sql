-- execution check: passes only when the result equals the expected table exactly
with expected(region, customer_count, order_count, total_amount) as (
    values ('north', 2, 3, 63.25), ('south', 1, 1, 42.25), ('west', 1, 0, 0.00)
),
actual as (
    select region, customer_count, order_count, total_amount from {{ ref('region_revenue') }}
)
(select * from expected except select * from actual)
union all
(select * from actual except select * from expected)
