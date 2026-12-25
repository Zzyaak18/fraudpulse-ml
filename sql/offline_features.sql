-- Unix seconds. RANGE excludes *all* concurrent peers, including the scored event.
WITH clients AS (
 SELECT tx, count(*) OVER h AS n1h, count(*) OVER d AS n24,
        coalesce(sum(amount) OVER d,0) AS sum24,
        count(DISTINCT terminal) OVER d AS diversity24,
        count(*) OVER w AS n14d, coalesce(avg(amount) OVER w,0) AS mean14,
        coalesce(stddev_pop(amount) OVER w,0) AS sd14,
        coalesce(ts - max(ts) OVER w,-1) AS since
 FROM events
 WINDOW h AS (PARTITION BY customer ORDER BY ts RANGE BETWEEN 3600 PRECEDING AND 1 PRECEDING),
 d AS (PARTITION BY customer ORDER BY ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
 w AS (PARTITION BY customer ORDER BY ts RANGE BETWEEN 1209600 PRECEDING AND 1 PRECEDING)
), terminals AS (
 SELECT tx, count(*) OVER d AS visits24, coalesce(sum(amount) OVER d,0) AS sales24,
        count(DISTINCT customer) OVER d AS reach24, count(*) OVER w AS visits14,
        count(*) OVER mature AS known, coalesce(sum(y) OVER mature,0)::BIGINT AS bad
 FROM events
 WINDOW d AS (PARTITION BY terminal ORDER BY ts RANGE BETWEEN 86400 PRECEDING AND 1 PRECEDING),
 w AS (PARTITION BY terminal ORDER BY ts RANGE BETWEEN 1209600 PRECEDING AND 1 PRECEDING),
 mature AS (PARTITION BY terminal ORDER BY ts RANGE BETWEEN 1209600 PRECEDING AND 604800 PRECEDING)
), pairs AS (
 SELECT tx, count(*) OVER p AS pair14, coalesce(ts - max(ts) OVER p,-1) AS pair_since
 FROM events
 WINDOW p AS (PARTITION BY customer,terminal ORDER BY ts RANGE BETWEEN 1209600 PRECEDING AND 1 PRECEDING)
)
SELECT *, (ts // 3600) % 24 AS hour, (ts // 86400 + 3) % 7 AS weekday,
 amount / (mean14 + 1) AS ratio, (amount-mean14)/(sd14+1) AS z_amount,
 n1h/(1+n24) AS velocity, bad/(known+2) AS bad_rate, (pair14=0)::INTEGER AS new_pair
FROM events JOIN clients USING(tx) JOIN terminals USING(tx) JOIN pairs USING(tx)
ORDER BY ts,tx
