; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6), i32, i32, i32)

declare <128 x i16> @llvm.hivm.vci.v128i16(i16, i32)

declare <128 x i16> @llvm.hivm.vdups.z.v128i16(i16, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vmin.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcmin.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vdup.z.v128i16(<128 x i16>, <256 x i1>, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.vstsx1.v128i16(<128 x i16>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8>, <256 x i8>)

declare <128 x i16> @llvm.hivm.vmax.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vcmax.u.x.v128i16(<128 x i16>, <256 x i1>)

declare <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

declare <256 x i1> @llvm.hivm.pset.b8(i32)

declare { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.vcmp.eq.u.z.v256i8(<256 x i8>, <256 x i8>, <256 x i1>)

declare <128 x i16> @llvm.hivm.chistv2.m(<128 x i16>, <256 x i8>, <256 x i1>, i32)

declare <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16>, <128 x i16>, <256 x i1>)

declare void @llvm.hivm.mem.bar.vld.vst()

define void @__pypto_vf__preplanned_vector__2_3(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 21504
  %4 = getelementptr i16, ptr addrspace(6) %0, i64 38912
  %5 = getelementptr i16, ptr addrspace(6) %0, i64 39296
  br label %6

6:                                                ; preds = %aivscope.latch, %2
  %7 = phi i64 [ %76, %aivscope.latch ], [ 0, %2 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %77

9:                                                ; preds = %6
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = add i64 %1, -511
  %12 = trunc i64 %11 to i16
  %13 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %3, i32 0, i32 0, i32 0)
  %14 = call <128 x i16> @llvm.hivm.vldsx1.v128i16(ptr addrspace(6) %3, i32 256, i32 0, i32 0)
  %15 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 0, i32 0)
  %16 = call <128 x i16> @llvm.hivm.vci.v128i16(i16 128, i32 0)
  %17 = sdiv i64 %1, 512
  %18 = mul i64 %17, 512
  %19 = icmp ne i64 %1, %18
  %20 = icmp slt i64 %1, 0
  %21 = icmp ne i1 %20, false
  %22 = and i1 %19, %21
  %23 = add i64 %17, -1
  %24 = select i1 %22, i64 %23, i64 %17
  %25 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 %12, <256 x i1> %10, i32 1)
  %26 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 -1, <256 x i1> %10, i32 1)
  %27 = call <128 x i16> @llvm.hivm.vdups.z.v128i16(i16 0, <256 x i1> %10, i32 1)
  %28 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %13, <128 x i16> %25, <256 x i1> %10)
  %29 = call <256 x i1> @llvm.hivm.vcmp.ge.u.z.v128i16(<128 x i16> %14, <128 x i16> %25, <256 x i1> %10)
  %30 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %15, <128 x i16> %26, <256 x i1> %28)
  %31 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %16, <128 x i16> %26, <256 x i1> %29)
  %32 = call <128 x i16> @llvm.hivm.vmin.u.x.v128i16(<128 x i16> %30, <128 x i16> %31, <256 x i1> %10)
  %33 = call <128 x i16> @llvm.hivm.vcmin.u.x.v128i16(<128 x i16> %32, <256 x i1> %10)
  %34 = call <128 x i16> @llvm.hivm.vdup.z.v128i16(<128 x i16> %33, <256 x i1> %10, i32 1)
  %35 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %15, <128 x i16> %34, <256 x i1> %10)
  %36 = call <256 x i1> @llvm.hivm.vcmp.lt.u.z.v128i16(<128 x i16> %16, <128 x i16> %34, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %34, ptr addrspace(6) %4, i32 0, i32 1, i32 0, <256 x i1> %10)
  %37 = bitcast <128 x i16> %34 to <256 x i8>
  %38 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vdintlv.v256i8(<256 x i8> %37, <256 x i8> %37)
  %39 = extractvalue { <256 x i8>, <256 x i8> } %38, 0
  %40 = extractvalue { <256 x i8>, <256 x i8> } %38, 1
  %41 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %13, <128 x i16> %27, <256 x i1> %35)
  %42 = call <128 x i16> @llvm.hivm.vsel.v128i16(<128 x i16> %14, <128 x i16> %27, <256 x i1> %36)
  %43 = call <128 x i16> @llvm.hivm.vmax.u.x.v128i16(<128 x i16> %41, <128 x i16> %42, <256 x i1> %10)
  %44 = call <128 x i16> @llvm.hivm.vcmax.u.x.v128i16(<128 x i16> %43, <256 x i1> %10)
  %45 = call <128 x i16> @llvm.hivm.vdup.z.v128i16(<128 x i16> %44, <256 x i1> %10, i32 1)
  %46 = call <128 x i16> @llvm.hivm.vsub.u.x.v128i16(<128 x i16> %25, <128 x i16> %45, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %46, ptr addrspace(6) %4, i32 256, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vst.vld()
  %47 = call <256 x i1> @llvm.hivm.pset.b8(i32 0)
  br label %48

48:                                               ; preds = %55, %9
  %49 = phi i64 [ %72, %55 ], [ 0, %9 ]
  %50 = phi <128 x i16> [ %68, %55 ], [ %27, %9 ]
  %51 = phi <128 x i16> [ %69, %55 ], [ %27, %9 ]
  %52 = phi <128 x i16> [ %70, %55 ], [ %27, %9 ]
  %53 = phi <128 x i16> [ %71, %55 ], [ %27, %9 ]
  %54 = icmp slt i64 %49, %24
  br i1 %54, label %55, label %73

55:                                               ; preds = %48
  %56 = mul i64 %49, 1024
  %57 = add i64 %56, 512
  %58 = getelementptr i8, ptr addrspace(6) %0, i64 %56
  %59 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6) %58, i32 0, i32 11, i32 0)
  %60 = extractvalue { <256 x i8>, <256 x i8> } %59, 0
  %61 = extractvalue { <256 x i8>, <256 x i8> } %59, 1
  %62 = getelementptr i8, ptr addrspace(6) %0, i64 %57
  %63 = call { <256 x i8>, <256 x i8> } @llvm.hivm.vldsx2.v256i8(ptr addrspace(6) %62, i32 0, i32 11, i32 0)
  %64 = extractvalue { <256 x i8>, <256 x i8> } %63, 0
  %65 = extractvalue { <256 x i8>, <256 x i8> } %63, 1
  %66 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v256i8(<256 x i8> %61, <256 x i8> %39, <256 x i1> %47)
  %67 = call <256 x i1> @llvm.hivm.vcmp.eq.u.z.v256i8(<256 x i8> %65, <256 x i8> %39, <256 x i1> %47)
  %68 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %50, <256 x i8> %60, <256 x i1> %66, i32 0)
  %69 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %51, <256 x i8> %60, <256 x i1> %66, i32 1)
  %70 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %52, <256 x i8> %64, <256 x i1> %67, i32 0)
  %71 = call <128 x i16> @llvm.hivm.chistv2.m(<128 x i16> %53, <256 x i8> %64, <256 x i1> %67, i32 1)
  %72 = add i64 %49, 1
  br label %48

73:                                               ; preds = %48
  %74 = call <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16> %50, <128 x i16> %52, <256 x i1> %10)
  %75 = call <128 x i16> @llvm.hivm.vadd.u.x.v128i16(<128 x i16> %51, <128 x i16> %53, <256 x i1> %10)
  call void @llvm.hivm.mem.bar.vld.vst()
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %74, ptr addrspace(6) %5, i32 0, i32 1, i32 0, <256 x i1> %10)
  call void @llvm.hivm.vstsx1.v128i16(<128 x i16> %75, ptr addrspace(6) %5, i32 256, i32 1, i32 0, <256 x i1> %10)
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %73
  %76 = add i64 %7, 1
  br label %6, !llvm.loop !1

77:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
