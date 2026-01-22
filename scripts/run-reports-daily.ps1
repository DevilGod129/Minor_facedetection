# Generate Daily Report
param(
    [string]$Date = ""
)

if ($Date) {
    python utils\reports.py --daily $Date
} else {
    python utils\reports.py --daily
}
