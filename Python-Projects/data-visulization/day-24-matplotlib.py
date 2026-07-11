import matplotlib.pyplot as plt

months = ["Jan", "Feb", "Mar", "Apr"]
sales = [100, 120, 180, 250]

#plt.plot(months, sales)
plt.plot(months, sales, label="Sales")

plt.title("Monthly Sales")

plt.xlabel("Month")

plt.ylabel("Sales")

plt.grid(True)

plt.legend()

plt.show()

#plt.legend()

plt.show()

students = ["Rahul", "Aman", "Priya"]
marks = [80, 90, 95]
# plt.bar(students, marks)
# plt.title("Student Marks")
# plt.xlabel("Students")
# plt.ylabel("Marks")
#plt.grid(True)

#plt.savefig("sales_chart.png") #Saves the chart as an image.
#plt.show()

#marks = [45,55,60,65,70,72,75,80,85,90,95]

#plt.hist(marks)

#plt.show()

hours = [1,2,3,4,5,6]
marks = [35,45,55,65,75,90]

#plt.scatter(hours, marks)

#plt.show()

