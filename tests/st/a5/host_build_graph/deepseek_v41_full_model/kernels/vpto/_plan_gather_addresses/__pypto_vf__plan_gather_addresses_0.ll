; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6), i32, i32, i32)

declare <64 x i32> @llvm.hivm.vci.v64i32(i32, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <256 x i1> @llvm.hivm.pand.z(<256 x i1>, <256 x i1>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__plan_gather_addresses_0(ptr addrspace(6) %0, i64 %1, i32 %2, i32 %3, i32 %4, i32 %5) #0 {
  %7 = getelementptr i32, ptr addrspace(6) %0, i64 2048
  %8 = getelementptr i32, ptr addrspace(6) %0, i64 4096
  br label %9

9:                                                ; preds = %aivscope.latch, %6
  %10 = phi i64 [ %61, %aivscope.latch ], [ 0, %6 ]
  %11 = icmp slt i64 %10, 1
  br i1 %11, label %12, label %62

12:                                               ; preds = %9
  %13 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %14 = sdiv i64 %1, 64
  %15 = mul i64 %14, 64
  %16 = icmp ne i64 %1, %15
  %17 = icmp slt i64 %1, 0
  %18 = icmp ne i1 %17, false
  %19 = and i1 %16, %18
  %20 = add i64 %14, -1
  %21 = select i1 %19, i64 %20, i64 %14
  %22 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %13, i32 1)
  %23 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 15, <256 x i1> %13, i32 1)
  %24 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %2, <256 x i1> %13, i32 1)
  %25 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 0, <256 x i1> %13, i32 1)
  %26 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %3, <256 x i1> %13, i32 1)
  %27 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %4, <256 x i1> %13, i32 1)
  %28 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %5, <256 x i1> %13, i32 1)
  br label %29

29:                                               ; preds = %32, %12
  %30 = phi i64 [ %59, %32 ], [ 0, %12 ]
  %31 = icmp slt i64 %30, %21
  br i1 %31, label %32, label %60

32:                                               ; preds = %29
  %33 = mul i64 %30, 64
  %34 = trunc i64 %33 to i32
  %35 = mul i64 %33, 4
  %36 = getelementptr i8, ptr addrspace(6) %7, i64 %35
  %37 = call <64 x i32> @llvm.hivm.vldsx1.v64i32(ptr addrspace(6) %36, i32 0, i32 0, i32 0)
  %38 = call <64 x i32> @llvm.hivm.vci.v64i32(i32 %34, i32 0)
  %39 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %38, <64 x i32> %24, <256 x i1> %13)
  %40 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %37, i16 3, <256 x i1> %13)
  %41 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %37, <64 x i32> %25, <256 x i1> %13)
  %42 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %37, i16 4, <256 x i1> %13)
  %43 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %37, <64 x i32> %23, <256 x i1> %13)
  %44 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %41, <256 x i1> %39, <256 x i1> %13)
  %45 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %40, <64 x i32> %26, <256 x i1> %13)
  %46 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %42, <64 x i32> %27, <256 x i1> %13)
  %47 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %45, <256 x i1> %44, <256 x i1> %13)
  %48 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %46, <256 x i1> %47, <256 x i1> %13)
  %49 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %8, <64 x i32> %42, <256 x i1> %48)
  %50 = call <256 x i1> @llvm.hivm.vcmp.ge.s.z.v64i32(<64 x i32> %49, <64 x i32> %25, <256 x i1> %13)
  %51 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %49, <64 x i32> %28, <256 x i1> %13)
  %52 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %49, i16 4, <256 x i1> %13)
  %53 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %50, <256 x i1> %48, <256 x i1> %13)
  %54 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %52, <64 x i32> %43, <256 x i1> %13)
  %55 = call <256 x i1> @llvm.hivm.pand.z(<256 x i1> %51, <256 x i1> %53, <256 x i1> %13)
  %56 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %54, <64 x i32> %22, <256 x i1> %55)
  %57 = mul i64 %33, 4
  %58 = getelementptr i8, ptr addrspace(6) %0, i64 %57
  call void @llvm.hivm.vstsx1.v64i32(<64 x i32> %56, ptr addrspace(6) %58, i32 0, i32 2, i32 0, <256 x i1> %13)
  call void @llvm.hivm.mem.bar.vv.all()
  %59 = add i64 %30, 1
  br label %29

60:                                               ; preds = %29
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %60
  %61 = add i64 %10, 1
  br label %9, !llvm.loop !1

62:                                               ; preds = %9
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
