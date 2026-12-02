; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32>, i32, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__plan_gather_addresses_1(ptr addrspace(6) %0, i32 %1, i64 %2) #0 {
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 2048
  %5 = getelementptr i32, ptr addrspace(6) %0, i64 4096
  br label %6

6:                                                ; preds = %aivscope.latch, %3
  %7 = phi i64 [ %42, %aivscope.latch ], [ 0, %3 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %43

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %11 = sdiv i64 %2, 64
  %12 = mul i64 %11, 64
  %13 = icmp ne i64 %2, %12
  %14 = icmp slt i64 %2, 0
  %15 = icmp ne i1 %14, false
  %16 = and i1 %13, %15
  %17 = add i64 %11, -1
  %18 = select i1 %16, i64 %17, i64 %11
  %19 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %1, <256 x i1> %10, i32 1)
  %20 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %10, i32 1)
  br label %21

21:                                               ; preds = %24, %9
  %22 = phi i64 [ %40, %24 ], [ 0, %9 ]
  %23 = icmp slt i64 %22, %18
  br i1 %23, label %24, label %41

24:                                               ; preds = %21
  %25 = mul i64 %22, 64
  %26 = mul i64 %25, 4
  %27 = getelementptr i8, ptr addrspace(6) %4, i64 %26
  %28 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %27, i32 0, i32 0, i32 0)
  %29 = mul i64 %25, 4
  %30 = getelementptr i8, ptr addrspace(6) %0, i64 %29
  %31 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %30, i32 0, i32 0, i32 0)
  %32 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %28, i16 3, <256 x i1> %10)
  %33 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %31, <64 x i32> %20, <256 x i1> %10)
  %34 = call <64 x i32> @llvm.hivm.vsub.s.x.v64i32(<64 x i32> %19, <64 x i32> %32, <256 x i1> %10)
  %35 = call <64 x i32> @llvm.hivm.vmins.s.x.v64i32(<64 x i32> %34, i32 8, <256 x i1> %10)
  %36 = call <64 x i32> @llvm.hivm.vmaxs.s.x.v64i32(<64 x i32> %35, i32 0, <256 x i1> %10)
  %37 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %36, <64 x i32> %20, <256 x i1> %33)
  %38 = mul i64 %25, 4
  %39 = getelementptr i8, ptr addrspace(6) %5, i64 %38
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %37, ptr addrspace(6) %39, i32 0, i32 2, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vv.all()
  %40 = add i64 %22, 1
  br label %21

41:                                               ; preds = %21
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %41
  %42 = add i64 %7, 1
  br label %6, !llvm.loop !1

43:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
