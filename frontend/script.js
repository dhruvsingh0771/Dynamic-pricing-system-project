
const API_BASE_URL = "http://127.0.0.1:8000";

const pricingForm = document.getElementById("pricingForm");
const analyzeButton = document.getElementById("analyzeButton");

const resultBox = document.getElementById("resultBox");
const errorMessage = document.getElementById("errorMessage");

let revenueChart;

// Format currency
function formatCurrency(value) {
    const number = Number(value);

    if (!Number.isFinite(number)) {
        return "₹0.00";
    }

    return new Intl.NumberFormat("en-IN", {
        style: "currency",
        currency: "INR",
        maximumFractionDigits: 2
    }).format(number);
}

// Format numbers
function formatNumber(value) {
    const number = Number(value);

    if (!Number.isFinite(number)) {
        return "0";
    }

    return number.toLocaleString("en-IN", {
        maximumFractionDigits: 2
    });
}

// Initialize chart
function initializeChart() {
    const canvas = document.getElementById("revenueChart");

    if (!canvas || typeof Chart === "undefined") {
        console.error("Chart.js or revenueChart canvas is missing.");
        return;
    }

    revenueChart = new Chart(canvas, {
        type: "bar",

        data: {
            labels: ["Current Revenue", "Recommended Revenue"],

            datasets: [{
                label: "Expected Revenue",
                data: [0, 0],

                backgroundColor: [
                    "#94a3b8",
                    "#6366f1"
                ],

                borderRadius: 8,
                barThickness: 55
            }]
        },

        options: {
            responsive: true,
            maintainAspectRatio: false,

            plugins: {
                legend: {
                    display: false
                },

                tooltip: {
                    callbacks: {
                        label: function(context) {
                            return formatCurrency(context.raw);
                        }
                    }
                }
            },

            scales: {
                y: {
                    beginAtZero: true,

                    ticks: {
                        callback: function(value) {
                            return "₹" + value;
                        }
                    }
                }
            }
        }
    });
}

// Update chart
function updateChart(currentRevenue, recommendedRevenue) {
    if (!revenueChart) {
        console.warn("Revenue chart is not initialized.");
        return;
    }

    revenueChart.data.datasets[0].data = [
        Number(currentRevenue) || 0,
        Number(recommendedRevenue) || 0
    ];

    revenueChart.update();
}

// Display pricing result


function displayResult(data) {
    console.log("Pricing result received:", data);

    resultBox.classList.remove("hidden");
    errorMessage.classList.add("hidden");

    const currentPrice = Number(data.current_price);
    const recommendedPrice = Number(data.recommended_price);

    // Update Demand Forecast Chart
    updateDemandForecastChart(
        document.getElementById("productId").value,
        document.getElementById("currentPrice").value,
        document.getElementById("views").value
    );

    // Recommended price
    document.getElementById("recommendedPrice").textContent =
        formatCurrency(recommendedPrice);

    // Predicted demand
    document.getElementById("predictedDemand").textContent =
        formatNumber(data.predicted_hourly_demand);

    // Expected revenue
    document.getElementById("expectedRevenue").textContent =
        formatCurrency(data.expected_hourly_revenue);

    // Friendly pricing status
    const statusElement = document.getElementById("pricingStatus");

    if (data.boundary_limited) {
        statusElement.textContent = "Limited by historical price bounds";
    } else {
        statusElement.textContent = "Price optimized";
    }

    // Dashboard KPI metrics
    document.getElementById("currentRevenue").textContent =
        formatCurrency(data.current_revenue);

    document.getElementById("recommendedRevenue").textContent =
        formatCurrency(data.expected_hourly_revenue);

    document.getElementById("revenueImprovement").textContent =
        formatNumber(data.revenue_improvement_percent) + "%";

    // Pricing Insights
    const insightElement =
        document.getElementById("pricingInsightText");

    const unconstrainedPrice =
        Number(data.unconstrained_optimal_price);

    const priceChangePercent =
        currentPrice > 0
            ? ((recommendedPrice - currentPrice) / currentPrice) * 100
            : 0;

    const insightText =
        `The model's unconstrained optimal price was ${formatCurrency(unconstrainedPrice)}. ` +
        `The recommendation is ${formatCurrency(recommendedPrice)}, ` +
        `a ${formatNumber(priceChangePercent)}% change from the current price. ` +
        `Historical price bounds and guardrails ${data.boundary_limited ? "restricted" : "did not restrict"} the recommendation. ` +
        `Estimated revenue improvement is ${formatNumber(data.revenue_improvement_percent)}%.`;

    if (insightElement) {
        insightElement.textContent = insightText;
    } else {
        console.error("pricingInsightText element is missing.");
    }

    // Update revenue chart
    updateChart(
        data.current_revenue,
        data.expected_hourly_revenue
    );

    console.log("Pricing status updated:", statusElement.textContent);
    console.log("Pricing insights updated:", insightText);
    console.log("Result displayed successfully.");
}


// Display errors
function displayError(message) {
    errorMessage.classList.remove("hidden");
    errorMessage.textContent = message;

    console.error("Pricing error:", message);
}

// Handle Analyze button click
if (analyzeButton && pricingForm) {

    // Ensure button does not submit the form
    analyzeButton.setAttribute("type", "button");

    analyzeButton.addEventListener("click", async function(event) {

        event.preventDefault();

        console.log("Analyze button clicked. No form submission.");

        if (!pricingForm.checkValidity()) {
            pricingForm.reportValidity();
            return;
        }

        const productId =
            document.getElementById("productId").value.trim();

        const views =
            document.getElementById("views").value;

        const currentPrice =
            document.getElementById("currentPrice").value;

        analyzeButton.disabled = true;
        analyzeButton.textContent = "Analyzing...";

        errorMessage.classList.add("hidden");

        try {
            const url =
                `${API_BASE_URL}/api/products/${encodeURIComponent(productId)}/pricing?views=${encodeURIComponent(views)}&price=${encodeURIComponent(currentPrice)}`;

            console.log("Sending request:", url);

            const response = await fetch(url);

            const data = await response.json();

            if (!response.ok) {
                throw new Error(
                    data.detail || "Pricing analysis failed."
                );
            }

            displayResult(data);

        } catch (error) {
            console.error("Pricing request failed:", error);

            displayError(
                error.message === "Failed to fetch"
                    ? "Unable to connect to the backend. Please start the FastAPI server."
                    : error.message
            );

        } finally {
            analyzeButton.disabled = false;
            analyzeButton.textContent = "Analyze & Optimize Price";
        }
    });

} else {
    console.error("Pricing form or Analyze button not found.");
}

// Load dashboard
async function loadDashboard() {
    try {
        const response = await fetch(`${API_BASE_URL}/`);

        if (response.ok) {
            document.getElementById("totalProducts").textContent = "1";
        }

    } catch (error) {
        console.log("Backend is not currently available.");
    }
}

/* =====================================
   PRICEPULSE - DEMAND FORECAST CHART
===================================== */

let demandChart = null;

async function updateDemandForecastChart(productId, price, views) {
    const canvas = document.getElementById("demandChart");

    if (!canvas) {
        console.error("Demand chart canvas not found.");
        return;
    }

    const labels = [];
    const forecastValues = [];

    const now = new Date();

    try {
        // Request forecasts for the next 24 hours
        const forecastRequests = [];

        for (let i = 0; i < 24; i++) {
            const forecastTime = new Date(now);
            forecastTime.setUTCHours(now.getUTCHours() + i, 0, 0, 0);

            const hourLabel = forecastTime.toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
                timeZone: "UTC"
            });

            labels.push(hourLabel);

            const url =
                `http://127.0.0.1:8000/api/products/${productId}/forecast` +
                `?price=${encodeURIComponent(price)}` +
                `&views=${encodeURIComponent(views)}` +
                `&hour=${encodeURIComponent(forecastTime.toISOString())}`;

            forecastRequests.push(
                fetch(url).then(async response => {
                    if (!response.ok) {
                        throw new Error("Forecast API request failed.");
                    }

                    return response.json();
                })
            );
        }

        const results = await Promise.all(forecastRequests);

        results.forEach(result => {
            forecastValues.push(
                Number(result.predicted_demand)
            );
        });

        // Destroy the previous chart before creating a new one
        if (demandChart) {
            demandChart.destroy();
        }

        demandChart = new Chart(canvas, {
            type: "line",

            data: {
                labels: labels,

                datasets: [{
                    label: "Predicted Hourly Demand",

                    data: forecastValues,

                    borderColor: "#6366f1",
                    backgroundColor: "rgba(99, 102, 241, 0.12)",

                    borderWidth: 3,

                    fill: true,

                    tension: 0.4,

                    pointRadius: 3,
                    pointHoverRadius: 7,

                    pointBackgroundColor: "#4f46e5",
                    pointBorderColor: "#ffffff",
                    pointBorderWidth: 2
                }]
            },

            options: {
                responsive: true,
                maintainAspectRatio: false,

                interaction: {
                    intersect: false,
                    mode: "index"
                },

                plugins: {
                    legend: {
                        display: true,
                        position: "top"
                    },

                    tooltip: {
                        backgroundColor: "#1e1b4b",

                        titleColor: "#ffffff",
                        bodyColor: "#e0e7ff",

                        padding: 12,

                        callbacks: {
                            label: function(context) {
                                return (
                                    "Predicted Demand: " +
                                    context.parsed.y.toFixed(2) +
                                    " units/hour"
                                );
                            }
                        }
                    }
                },

                scales: {
                    x: {
                        title: {
                            display: true,
                            text: "Forecast Hour"
                        },

                        grid: {
                            display: false
                        }
                    },

                    y: {
                        beginAtZero: true,

                        title: {
                            display: true,
                            text: "Predicted Demand"
                        }
                    }
                }
            }
        });

        console.log("Demand forecast chart updated.");

    } catch (error) {
        console.error("Demand Forecast Error:", error);
    }
}


// Start application
initializeChart();
loadDashboard();
